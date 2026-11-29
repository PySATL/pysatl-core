"""
Computation and Sampling Strategies

This module defines strategies for computing distribution characteristics
and generating random samples.
"""

from __future__ import annotations

__author__ = "Leonid Elkin, Mikhail Mikhailov, Irina Sergeeva"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import math
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np

from pysatl_core.distributions.computations.computation import EvaluatorMethod, FitterMethod
from pysatl_core.distributions.computations.options import (
    EdgeOptionsDescriptor,
    ResolvedEdgeOptions,
    _BaseOption,
)
from pysatl_core.distributions.registry import characteristic_registry
from pysatl_core.distributions.support import ContinuousSupport, ExplicitTableDiscreteSupport
from pysatl_core.types import Method, NumericArray

_planning_stack: ContextVar[tuple[tuple[object, str], ...]] = ContextVar(
    "planning_stack", default=()
)
_preparing_stack: ContextVar[tuple[tuple[object, str], ...]] = ContextVar(
    "preparing_stack", default=()
)

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterator, Mapping

    from pysatl_core.distributions.computations.options import StepOptions
    from pysatl_core.distributions.distribution import Distribution
    from pysatl_core.distributions.registry.graph import RegistryView
    from pysatl_core.distributions.registry.graph_primitives import (
        ComputationEdgeMeta,
        EdgeMeta,
    )
    from pysatl_core.types import GenericCharacteristicName, LabelName


# --------------------------------------------------------------------------- #
# Execution plan (introspection of how a strategy will compute a state)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class ComputationStep:
    """
    One step of a strategy's execution plan for a target characteristic.

    Attributes
    ----------
    target : GenericCharacteristicName
        Characteristic produced by this step.
    sources : tuple[GenericCharacteristicName, ...]
        Characteristics consumed by this step.
    edge_kind : str
        Underlying edge kind: ``"entry_loop"`` or ``"computation"``.
    method_name : str
        Human-readable identifier of the underlying method (descriptor
        ``name`` when available, otherwise ``target``).
    options_descriptor : EdgeOptionsDescriptor
        Compact descriptor describing which user-supplied options will
        be consumed at this step.  Empty for self-loop steps.
    """

    target: GenericCharacteristicName
    sources: tuple[GenericCharacteristicName, ...]
    edge_kind: str
    method_name: str
    options_descriptor: EdgeOptionsDescriptor = field(default_factory=EdgeOptionsDescriptor)


@dataclass(frozen=True, slots=True)
class ComputationPlan:
    """
    Plan describing how a strategy will compute ``target`` for a distribution.

    Attributes
    ----------
    target : GenericCharacteristicName
        Characteristic the plan resolves.
    source : GenericCharacteristicName
        Starting characteristic of the plan (a self-loop characteristic
        in :attr:`Distribution.entry_computations`).
    steps : tuple[ComputationStep, ...]
        Ordered sequence of steps.  For a single-loop plan there is
        exactly one step ``source -> source``; for a conversion plan
        the first step starts at ``source`` and the last step targets
        ``target``.
    """

    target: GenericCharacteristicName
    source: GenericCharacteristicName
    steps: tuple[ComputationStep, ...]
    variant_name: str | None = None
    mode: str = "evaluate"
    domain: tuple[float, float] | None = None
    dependencies: tuple[ParentComputationPlan, ...] = ()
    source_plan: ComputationPlan | None = None

    def required_options(self) -> tuple[str, ...]:
        """
        Return the names of all options that may be consumed by the plan.

        Useful for users that want to know which keyword arguments are
        meaningful for a particular ``query_method`` / ``calculate_characteristic``
        call.
        """
        seen: dict[str, None] = {}
        for step in self.steps:
            for opt in step.options_descriptor.options:
                seen.setdefault(opt.name, None)
        return tuple(seen)

    def required_characteristic_options(self) -> tuple[str, ...]:
        """
        Return the names of all *characteristic* options across all steps.

        These are the options that are intrinsic to the characteristic and
        should be broadcast to every step that declares them.  They also
        affect the cache key.
        """
        seen: dict[str, None] = {}
        for step in self.steps:
            for opt in step.options_descriptor.characteristic_options:
                seen.setdefault(opt.name, None)
        return tuple(seen)

    def required_computation_options(self) -> tuple[str, ...]:
        """
        Return the names of all *computation* options across all steps.

        These are fitter-specific options that control numerical algorithms.
        Both computation and characteristic options affect prepared cache keys.
        """
        seen: dict[str, None] = {}
        for step in self.steps:
            for opt in step.options_descriptor.computation_options:
                seen.setdefault(opt.name, None)
        return tuple(seen)

    def with_options(self, step_index: int, **kwargs: Any) -> dict[int, ResolvedEdgeOptions]:
        """
        Create a :data:`StepOptions` mapping with validated options for one step.

        This is the recommended way to build the ``options`` parameter for
        :meth:`ComputationStrategy.query_method`.  Call it once per step
        that needs non-default options and merge the results::

            plan = distr.explain_computation_path("ppf")
            opts = plan.with_options(0, tol=0.1) | plan.with_options(1, eps=1e-3)
            ppf = distr.query_method("ppf", options=opts)

        Option values are validated eagerly (type-cast + predicate check)
        so errors surface here rather than deep inside the strategy.

        Parameters
        ----------
        step_index : int
            0-based index into :attr:`steps`.
        **kwargs : Any
            Option values for that step.

        Returns
        -------
        dict[int, ResolvedEdgeOptions]
            A single-entry :data:`StepOptions` mapping that can be
            merged with other such mappings via ``|``.

        Raises
        ------
        IndexError
            If ``step_index`` is out of range.
        TypeError
            If a value cannot be cast to the declared type.
        ValueError
            If a value fails the option's validation predicate.
        """
        if step_index < 0 or step_index >= len(self.steps):
            raise IndexError(
                f"step_index {step_index} out of range for plan with {len(self.steps)} steps."
            )
        resolved = self.steps[step_index].options_descriptor.with_values(**kwargs)
        return {step_index: resolved}


# --------------------------------------------------------------------------- #
# Cached plan (internal — keeps actual edge / loop refs alongside ComputationPlan)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class ParentComputationPlan:
    """One role/characteristic dependency and the parent's own selected plan."""

    role: str
    characteristic: str
    domain: tuple[float, float] | None
    plan: ComputationPlan


@dataclass(frozen=True, slots=True)
class _DependencyExecution:
    parent: Distribution
    public: ParentComputationPlan


@dataclass(frozen=True, slots=True)
class _CachedPlan:
    plan: ComputationPlan
    loop_method: Method[Any, Any] | None
    edges: tuple[ComputationEdgeMeta, ...]
    dependencies: tuple[_DependencyExecution, ...] = ()
    effective_options: dict[str, Any] = field(default_factory=dict)
    source_plan: ComputationPlan | None = None
    edge_options: tuple[dict[str, Any], ...] = ()
    extra_plans: tuple[ComputationPlan, ...] = ()
    distribution_identity: object = None


@dataclass(frozen=True, slots=True)
class _PreparedMethod:
    method: Method[Any, Any]
    token: object = field(default_factory=object)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _make_hashable(value: Any) -> Hashable:
    """
    Convert a possibly-unhashable option value into a stable hashable key.

    Lists / tuples become tuples of recursively hashable items.  Dicts
    and sets become sorted ``frozenset``s of hashable pairs / items.
    Everything that is already hashable is returned as-is.  As a last
    resort the value is keyed by its ``repr`` so two equal objects
    produce the same key while still keeping the cache safe.
    """
    if isinstance(value, str | bytes):
        return value
    if isinstance(value, dict):
        return frozenset((k, _make_hashable(v)) for k, v in value.items())
    if isinstance(value, list | tuple):
        return tuple(_make_hashable(v) for v in value)
    if isinstance(value, set | frozenset):
        return frozenset(_make_hashable(v) for v in value)
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return cast("Hashable", value)


def _freeze_options(resolved: Mapping[str, Any]) -> frozenset[tuple[str, Hashable]]:
    """Freeze a resolved-options mapping into a stable hashable key."""
    return frozenset((name, _make_hashable(val)) for name, val in resolved.items())


def _resolve_option_group(
    options: tuple[_BaseOption, ...],
    per_step_values: Mapping[str, Any],
    fallback_values: Mapping[str, Any],
    *,
    option_kind: str,
) -> dict[str, Any]:
    """Resolve one option group with per-step values taking precedence."""
    resolved: dict[str, Any] = {}
    for option in options:
        if option.name in per_step_values:
            raw = per_step_values[option.name]
        elif option.name in fallback_values:
            raw = fallback_values[option.name]
        else:
            raw = option.default
        try:
            value = option.type(raw)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"{option_kind} option '{option.name}': cannot convert "
                f"{raw!r} to {option.type.__name__}"
            ) from exc
        if option.validate is not None and not option.validate(value):
            raise ValueError(
                f"{option_kind} option '{option.name}': value {value!r} failed validation."
            )
        resolved[option.name] = value
    return resolved


def _resolve_step_options(
    descriptor: EdgeOptionsDescriptor,
    step_idx: int,
    step_options: StepOptions | None,
    characteristic_options: Mapping[str, Any],
    computation_defaults: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Resolve characteristic and computation options for a single edge/step.

    Resolution order
    ----------------
    *Characteristic options* (affect cache key, broadcast across all steps):
        1. ``step_options[step_idx].values`` for keys that are characteristic options
        2. ``characteristic_options`` shared dict
        3. Declared ``CharacteristicOption.default``

    *Computation options* (affect cache key, fitter-specific):
        1. ``step_options[step_idx].values`` for keys that are computation options
        2. ``computation_defaults`` dict
        3. Declared ``ComputationOption.default``

    Parameters
    ----------
    descriptor : EdgeOptionsDescriptor
        Option contract of the step being resolved.
    step_idx : int
        0-based step index (used to look up per-step overrides).
    step_options : StepOptions | None
        Per-step caller overrides (keyed by step index).
    characteristic_options : Mapping[str, Any]
        Shared characteristic options broadcast to every step.
    computation_defaults : Mapping[str, Any]
        Strategy/call-level computation defaults (between hardcoded and per-step).

    Returns
    -------
    tuple[dict[str, Any], dict[str, Any]]
        ``(char_resolved, comp_resolved)`` — characteristic and computation
        option dicts respectively.
    """
    step_resolved = step_options.get(step_idx) if step_options else None
    per_step_values: dict[str, Any] = step_resolved.values if step_resolved is not None else {}

    char_resolved = _resolve_option_group(
        descriptor.characteristic_options,
        per_step_values,
        characteristic_options,
        option_kind="Characteristic",
    )
    comp_resolved = _resolve_option_group(
        descriptor.computation_options,
        per_step_values,
        computation_defaults,
        option_kind="Computation",
    )

    return char_resolved, comp_resolved


# --------------------------------------------------------------------------- #
# Strategy protocol & default implementation
# --------------------------------------------------------------------------- #


class ComputationStrategy(Protocol):
    """Strategies plan without preparation and execute the exact returned plan."""

    def query_method(
        self,
        state: GenericCharacteristicName,
        distr: Distribution,
        options: StepOptions | None = None,
        *,
        characteristic_options: Mapping[str, Any] | None = None,
        computation_defaults: Mapping[str, Any] | None = None,
        domain: tuple[float, float] | None = None,
        variant_name: LabelName | None = None,
    ) -> Method[Any, Any]: ...

    def explain_computation_path(
        self,
        state: GenericCharacteristicName,
        distr: Distribution,
        options: StepOptions | None = None,
        *,
        characteristic_options: Mapping[str, Any] | None = None,
        computation_defaults: Mapping[str, Any] | None = None,
        domain: tuple[float, float] | None = None,
        variant_name: LabelName | None = None,
    ) -> ComputationPlan: ...

    def prepare_plan(self, plan: ComputationPlan, distr: Distribution) -> Method[Any, Any]: ...


class _PreparedInputs:
    """Distribution interface with the chosen, already prepared source methods."""

    def __init__(self, distribution: Distribution, methods: Mapping[str, Method[Any, Any]]) -> None:
        self._distribution = distribution
        self._methods = dict(methods)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._distribution, name)

    def query_method(self, state: str, *args: Any, **kwargs: Any) -> Method[Any, Any]:
        if state in self._methods:
            method = self._methods[state]
            support = self._distribution.support
            if state not in {"pdf", "pmf", "cdf"} or not isinstance(support, ContinuousSupport):
                return method

            # Numerical conversions may inspect outside a finite support. Apply
            # exact probability boundaries without evaluating a bounded fitter there.
            def bounded(data: Any, **options: Any) -> Any:
                array = np.asarray(data, dtype=float)
                flat = array.reshape(-1)
                outside = (flat < support.left) | (flat > support.right)
                if not np.any(outside):
                    return method(data, **options)
                values = np.zeros(flat.shape, dtype=float)
                if state == "cdf":
                    values[flat > support.right] = 1.0
                inside = ~outside
                if np.any(inside):
                    values[inside] = np.asarray(method(flat[inside], **options)).reshape(-1)
                return values.reshape(array.shape)

            return cast(Method[Any, Any], bounded)
        return self._distribution.query_method(state, *args, **kwargs)


class _NoPlan(RuntimeError):
    pass


class _DependencyCycle(_NoPlan):
    pass


class DefaultComputationStrategy:
    """Plan own variants and conversions, delegating parents through their policy.

    Plans pin choices for the complete request. Prepared keys retain snapshot
    identities, effective options, domains and dependency tokens (#150). Entry
    bindings are reusable; conversion evaluators remain uncacheable.
    """

    def __init__(
        self, enable_caching: bool = False, computation_defaults: Mapping[str, Any] | None = None
    ) -> None:
        self._enable_caching = enable_caching
        self._computation_defaults = dict(computation_defaults or {})
        self._cache: dict[Hashable, _PreparedMethod] = {}
        self._entry_cache: dict[Hashable, _PreparedMethod] = {}
        self._path_cache: dict[Hashable, _CachedPlan] = {}
        self._plans: dict[int, _CachedPlan] = {}
        self._routes: dict[tuple[object, str, str], tuple[ComputationEdgeMeta, ...]] = {}

    def __deepcopy__(self, memo: dict[int, Any]) -> DefaultComputationStrategy:
        from copy import copy

        cloned = copy(self)
        cloned._cache = {}
        cloned._entry_cache = {}
        cloned._path_cache = {}
        cloned._plans = {}
        cloned._routes = {}
        cloned._computation_defaults = dict(self._computation_defaults)
        return cloned

    @property
    def is_caching_enabled(self) -> bool:
        return self._enable_caching

    @staticmethod
    def _pick_loop_edge(state: GenericCharacteristicName, view: RegistryView) -> EdgeMeta | None:
        loops = view.variants(state, state)
        return next(iter(loops.values())) if loops else None

    def _remember(self, key: Hashable, cached: _CachedPlan) -> ComputationPlan:
        self._path_cache[key] = cached
        self._plans[id(cached.plan)] = cached
        return cached.plan

    @staticmethod
    def _domain(domain: tuple[float, float] | None) -> tuple[float, float] | None:
        if domain is None:
            return None
        if len(domain) != 2:
            raise ValueError("domain must have two endpoints.")
        left, right = map(float, domain)
        if math.isnan(left) or math.isnan(right) or left > right:
            raise ValueError("domain must be ordered and cannot contain NaN.")
        return left, right

    @staticmethod
    def _support_domain(distr: Distribution) -> tuple[float, float] | None:
        support = distr.support
        if isinstance(support, ContinuousSupport):
            return float(support.left), float(support.right)
        if isinstance(support, ExplicitTableDiscreteSupport):
            points = np.asarray(support.points, dtype=float)
            return float(points.min()), float(points.max())
        return None

    def _entry_plan(
        self,
        distr: Distribution,
        state: str,
        name: str,
        method: Method[Any, Any],
        domain: tuple[float, float] | None,
        options: StepOptions | None,
        char: Mapping[str, Any],
        comp: Mapping[str, Any],
    ) -> _CachedPlan:
        from pysatl_core.transformations.transformation_method import TransformationMethod

        spec = method.spec if isinstance(method, TransformationMethod) else None
        coverage = domain
        if spec is not None and spec.requires_finite_domain:
            coverage = domain or ((0.0, 1.0) if state == "ppf" else self._support_domain(distr))
            if (
                coverage is None
                or not all(math.isfinite(x) for x in coverage)
                or coverage[0] >= coverage[1]
            ):
                raise _NoPlan(f"Variant '{name}' needs a known finite domain.")
        if spec is not None and spec.coverage is not None:
            required = coverage or self._support_domain(distr)
            if required is None or required[0] < spec.coverage[0] or required[1] > spec.coverage[1]:
                raise _NoPlan(f"Variant '{name}' does not cover the required domain.")
            coverage = required
        descriptor = (
            spec.options_descriptor if spec and spec.options_descriptor else EdgeOptionsDescriptor()
        )
        char_resolved, comp_resolved = _resolve_step_options(descriptor, 0, options, char, comp)
        effective = {**char_resolved, **comp_resolved}
        dependencies = []
        if spec is not None:
            state_data = distr.operation_state
            requirements = cast("Mapping[str, tuple[str, ...]]", spec.source_requirements)
            for role, characteristics in requirements.items():
                parent = distr.bases[role]
                for characteristic in characteristics:
                    required_domain = coverage
                    if spec.dependency_domains is not None:
                        required_domain = spec.dependency_domains(
                            state_data, coverage, role, characteristic
                        )
                    request: dict[str, Any] = {
                        "domain": required_domain,
                        "characteristic_options": dict(char),
                        "computation_defaults": dict(comp),
                    }
                    if spec.dependency_options is not None:
                        request.update(
                            spec.dependency_options(
                                state_data, coverage, role, characteristic, effective
                            )
                        )
                    parent_plan = distr.computation_policy.plan_parent(
                        parent, characteristic, **request
                    )
                    required_domain = self._domain(request.get("domain"))
                    if (
                        required_domain is not None
                        and parent_plan.domain is not None
                        and (
                            parent_plan.domain[0] > required_domain[0]
                            or parent_plan.domain[1] < required_domain[1]
                        )
                    ):
                        raise _NoPlan("The parent strategy returned insufficient domain coverage.")
                    dependencies.append(
                        _DependencyExecution(
                            parent,
                            ParentComputationPlan(
                                role, characteristic, parent_plan.domain, parent_plan
                            ),
                        )
                    )
        step = ComputationStep(state, (state,), "entry_loop", name, descriptor)
        public = ComputationPlan(
            state,
            state,
            (step,),
            name,
            spec.mode if spec is not None else "evaluate",
            coverage,
            tuple(dep.public for dep in dependencies),
        )
        return _CachedPlan(
            public,
            method,
            (),
            tuple(dependencies),
            effective_options=effective,
            distribution_identity=distr._computation_identity,
        )

    def explain_computation_path(
        self,
        state: GenericCharacteristicName,
        distr: Distribution,
        options: StepOptions | None = None,
        *,
        characteristic_options: Mapping[str, Any] | None = None,
        computation_defaults: Mapping[str, Any] | None = None,
        domain: tuple[float, float] | None = None,
        variant_name: LabelName | None = None,
    ) -> ComputationPlan:
        domain = self._domain(domain)
        if state == "ppf" and domain is not None and (domain[0] < 0 or domain[1] > 1):
            raise ValueError("PPF domain must be within [0, 1].")
        char = dict(characteristic_options or {})
        comp = self._computation_defaults | dict(computation_defaults or {})
        key = (
            distr._computation_identity,
            state,
            domain,
            variant_name,
            _freeze_options(char),
            _freeze_options(comp),
            tuple(sorted((i, _freeze_options(o.values)) for i, o in (options or {}).items())),
        )
        cached = self._path_cache.get(key)
        if cached is not None:
            return cached.plan
        guard_key = (distr._computation_identity, state)
        stack = _planning_stack.get()
        if guard_key in stack:
            raise _DependencyCycle(f"Cycle detected while planning '{state}'.")
        token = _planning_stack.set(stack + (guard_key,))
        try:
            failures = []
            cycles = []
            registry = characteristic_registry()
            view = registry.view(distr) if state in registry.declared_characteristics else None
            variants = distr.entry_computations.get(state, {})
            if variant_name is not None:
                names = [variant_name] if variant_name in variants else []
            else:
                preferred = distr.computation_policy.preferred_variants.get(state, ())
                default = None
                if view is not None:
                    edge = self._pick_loop_edge(state, view)
                    if edge is not None:
                        default = next(
                            (
                                name
                                for name, loop in view.variants(state, state).items()
                                if loop is edge
                            ),
                            None,
                        )
                order = [*preferred, *([default] if default else []), *variants]
                names = list(dict.fromkeys(n for n in order if n in variants))
            for name in names:
                try:
                    plan = self._entry_plan(
                        distr, state, name, variants[name], domain, options, char, comp
                    )
                    return self._remember(key, plan)
                except _NoPlan as exc:
                    failures.append(str(exc))
                    if isinstance(exc, _DependencyCycle):
                        cycles.append(exc)
            if view is not None and variant_name is None:
                for source in distr.entry_computations:
                    if source == state:
                        continue
                    route_key = (distr._computation_identity, source, state)
                    path = self._routes.get(route_key)
                    if path is None:
                        found = view.find_path(source, state)
                        path = tuple(found) if found else None
                    if not path:
                        continue
                    for candidate in self._candidate_paths(view, source, state, path):
                        try:
                            cached = self._conversion_plan(
                                distr, state, source, candidate, domain, options, char, comp
                            )
                            self._routes[route_key] = candidate
                            return self._remember(key, cached)
                        except _NoPlan as exc:
                            failures.append(str(exc))
                            if isinstance(exc, _DependencyCycle):
                                cycles.append(exc)
            if cycles:
                raise _DependencyCycle(
                    f"Cycle detected while planning '{state}'. No acyclic plan is applicable."
                ) from cycles[0]
            detail = "; ".join(failures)
            raise _NoPlan(f"No applicable plan for '{state}' from entry_computations. {detail}")
        finally:
            _planning_stack.reset(token)

    @staticmethod
    def _candidate_paths(
        view: RegistryView, source: str, target: str, first: tuple[ComputationEdgeMeta, ...]
    ) -> Iterator[tuple[ComputationEdgeMeta, ...]]:
        """Preserve the old path first; try other graph paths if it is inapplicable."""
        from collections import deque

        from pysatl_core.distributions.registry.graph_primitives import ComputationEdgeMeta

        yield first
        queue: deque[tuple[str, tuple[ComputationEdgeMeta, ...], frozenset[str]]] = deque(
            [(source, (), frozenset({source}))]
        )
        while queue:
            node, path, visited = queue.popleft()
            for destination, variants in view.successors(node).items():
                if destination in visited:
                    continue
                for edge in variants.values():
                    if not isinstance(edge, ComputationEdgeMeta):
                        continue
                    candidate = path + (edge,)
                    if destination == target:
                        if len(candidate) != len(first) or any(
                            a is not b for a, b in zip(candidate, first, strict=True)
                        ):
                            yield candidate
                    else:
                        queue.append((destination, candidate, visited | {destination}))

    def _conversion_plan(
        self,
        distr: Distribution,
        state: str,
        source: str,
        edges: tuple[ComputationEdgeMeta, ...],
        domain: tuple[float, float] | None,
        options: StepOptions | None,
        char: Mapping[str, Any],
        comp: Mapping[str, Any],
    ) -> _CachedPlan:
        edge_options = []
        for index, edge in enumerate(edges):
            char_resolved, comp_resolved = _resolve_step_options(
                edge.options_descriptor, index, options, char, comp
            )
            edge_options.append({**char_resolved, **comp_resolved})
        domains: dict[str, tuple[float, float] | None] = {state: domain}
        support_domain = self._support_domain(distr)
        for edge, effective in reversed(tuple(zip(edges, edge_options, strict=True))):
            needed = domains.get(edge.method.target)
            for required in edge.method.sources:
                required_domain = None
                if required == "ppf":
                    required_domain = (0.0, 1.0)
                elif required == "cdf" and edge.method.target == "ppf":
                    required_domain = support_domain
                elif required == "cdf" and edge.method.target == "pdf" and needed is not None:
                    h = float(effective.get("h", 1e-5))
                    required_domain = (needed[0] - 2 * h, needed[1] + 2 * h)
                elif required == "pdf" and edge.method.target == "cdf" and needed is not None:
                    required_domain = (-math.inf, needed[1])
                if required_domain is not None and support_domain is not None and required != "ppf":
                    clipped = (
                        max(required_domain[0], support_domain[0]),
                        min(required_domain[1], support_domain[1]),
                    )
                    required_domain = clipped if clipped[0] < clipped[1] else support_domain
                if required in domains:
                    existing = domains[required]
                    required_domain = (
                        None
                        if existing is None or required_domain is None
                        else (
                            min(existing[0], required_domain[0]),
                            max(existing[1], required_domain[1]),
                        )
                    )
                domains[required] = required_domain
        source_plan = self.explain_computation_path(
            source,
            distr,
            characteristic_options=char,
            computation_defaults=comp,
            domain=domains.get(source),
        )
        prepared_states = {source}
        extra = []
        for edge in edges:
            for required in edge.method.sources:
                if required not in prepared_states:
                    extra.append(
                        self.explain_computation_path(
                            required,
                            distr,
                            characteristic_options=char,
                            computation_defaults=comp,
                            domain=domains.get(required),
                        )
                    )
                    prepared_states.add(required)
            prepared_states.add(edge.method.target)
        steps = tuple(
            ComputationStep(
                e.method.target,
                tuple(e.method.sources),
                "computation",
                e.options_descriptor.name or e.method.target,
                e.options_descriptor,
            )
            for e in edges
        )
        public = ComputationPlan(
            state,
            source,
            steps,
            source_plan.variant_name,
            source_plan.mode,
            domain,
            source_plan.dependencies,
            source_plan,
        )
        return _CachedPlan(
            public,
            None,
            edges,
            source_plan=source_plan,
            edge_options=tuple(edge_options),
            extra_plans=tuple(extra),
            distribution_identity=distr._computation_identity,
        )

    def query_method(
        self,
        state: GenericCharacteristicName,
        distr: Distribution,
        options: StepOptions | None = None,
        *,
        characteristic_options: Mapping[str, Any] | None = None,
        computation_defaults: Mapping[str, Any] | None = None,
        domain: tuple[float, float] | None = None,
        variant_name: LabelName | None = None,
    ) -> Method[Any, Any]:
        if isinstance(distr, _PreparedInputs) and state in distr._methods:
            return distr._methods[state]
        plan = self.explain_computation_path(
            state,
            distr,
            options,
            characteristic_options=characteristic_options,
            computation_defaults=computation_defaults,
            domain=domain,
            variant_name=variant_name,
        )
        return self.prepare_plan(plan, distr)

    def prepare_plan(self, plan: ComputationPlan, distr: Distribution) -> Method[Any, Any]:
        cached = self._plans.get(id(plan))
        if (
            cached is None
            or cached.plan is not plan
            or cached.distribution_identity is not distr._computation_identity
        ):
            raise ValueError("Plan was not produced by this strategy for this snapshot.")
        guard_key = (distr._computation_identity, plan.target)
        stack = _preparing_stack.get()
        if guard_key in stack:
            raise _DependencyCycle(f"Cycle detected while preparing '{plan.target}'.")
        token = _preparing_stack.set(stack + (guard_key,))
        try:
            if cached.loop_method is not None:
                return self._prepare_entry(cached, distr)
            inputs = {}
            if cached.source_plan is not None:
                inputs[plan.source] = self.prepare_plan(cached.source_plan, distr)
            for extra in cached.extra_plans:
                inputs[extra.target] = self.prepare_plan(extra, distr)
            result = None
            for edge, effective in zip(cached.edges, cached.edge_options, strict=True):
                method = edge.method
                key = (
                    distr._computation_identity,
                    id(edge),
                    plan.domain,
                    _freeze_options(effective),
                    tuple((s, _Identity(inputs[s])) for s in method.sources),
                )
                prepared = self._cache.get(key) if self._enable_caching else None
                if prepared is None:
                    facade = cast("Distribution", _PreparedInputs(distr, inputs))
                    prepared = _PreparedMethod(method.prepare(facade, **effective))
                    if self._enable_caching and method.cacheable:
                        self._cache[key] = prepared
                inputs[method.target] = prepared.method
                result = prepared.method
            if result is None:
                raise RuntimeError("Empty conversion plan.")
            return result
        finally:
            _preparing_stack.reset(token)

    def _prepare_entry(self, cached: _CachedPlan, distr: Distribution) -> Method[Any, Any]:
        from pysatl_core.distributions.computations.computation import FittedComputationMethod
        from pysatl_core.transformations.transformation_method import TransformationMethod

        method = cached.loop_method
        assert method is not None
        if not isinstance(method, TransformationMethod):
            return method
        sources: dict[str, dict[str, Method[Any, Any]]] = {}
        for dep in cached.dependencies:
            selected = distr.computation_policy.prepare_parent(dep.parent, dep.public.plan)
            sources.setdefault(dep.public.role, {})[dep.public.characteristic] = selected
        identity = tuple((r, c, _Identity(m)) for r, cs in sources.items() for c, m in cs.items())
        key = (
            distr._computation_identity,
            id(method.spec),
            cached.plan.domain,
            _freeze_options(cached.effective_options),
            identity,
        )
        reuse_binding = self._enable_caching or method.spec.mode == "evaluate"
        prepared = self._entry_cache.get(key) if reuse_binding else None
        if prepared is not None:
            return prepared.method
        # No factory has been called before this point; every dependency has a plan.
        factory_result = method.spec.factory(distr.operation_state, sources)
        if method.spec.mode == "fit":
            if isinstance(factory_result, FitterMethod):
                fitted = factory_result.prepare(
                    distr, domain=cached.plan.domain, **cached.effective_options
                )
            else:
                raise TypeError("A fit factory must return FitterMethod.")
            func = fitted.func
            coverage = cached.plan.domain

            def checked(*args: Any, **options: Any) -> Any:
                if args and coverage is not None:
                    data = np.asarray(args[0], dtype=float)
                    if np.any(~np.isfinite(data) | (data < coverage[0]) | (data > coverage[1])):
                        raise ValueError(f"Argument lies outside prepared domain {coverage}.")
                return func(*args, **options)

            result: Method[Any, Any] = FittedComputationMethod(method.target, (), checked)
        elif isinstance(factory_result, EvaluatorMethod):
            result = factory_result.prepare(distr, **cached.effective_options)
        else:
            if isinstance(factory_result, FitterMethod):
                raise TypeError("An evaluate factory cannot return FitterMethod.")

            evaluator = factory_result

            def evaluate(*args: Any, **options: Any) -> Any:
                return evaluator(*args, **(cached.effective_options | options))

            result = FittedComputationMethod(method.target, (), evaluate)
        if reuse_binding:
            self._entry_cache[key] = _PreparedMethod(result)
        return result


@dataclass(frozen=True)
class _Identity:
    """Retain identity-bearing inputs so garbage collection cannot reuse their ids."""

    value: Any

    def __hash__(self) -> int:
        return id(self.value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Identity) and self.value is other.value


class SamplingStrategy(Protocol):
    """Protocol for strategies that generate samples from distributions."""

    def sample(self, n: int, distr: Distribution, **options: Any) -> NumericArray: ...
