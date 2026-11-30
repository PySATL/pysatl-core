"""
Computation and Sampling Strategies

This module defines strategies for computing distribution characteristics
and generating random samples.
"""

from __future__ import annotations

__author__ = "Leonid Elkin, Mikhail Mikhailov, Irina Sergeeva"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol, cast

from pysatl_core.distributions._entry_computations import EntryPlan
from pysatl_core.distributions.computations.options import (
    EdgeOptionsDescriptor,
    ResolvedEdgeOptions,
    _BaseOption,
)
from pysatl_core.distributions.registry import characteristic_registry
from pysatl_core.types import Method, NumericArray

if TYPE_CHECKING:
    from collections.abc import Hashable, Mapping

    from pysatl_core.distributions.computations.computation import (
        AnalyticalComputation,
        ComputationMethodUnion,
        FittedComputationMethod,
    )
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
        Underlying edge kind: ``"entry_loop"``,
        ``"entry_loop"`` or ``"computation"``.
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
    source_plans : tuple[ComputationPlan, ...]
        All initial source plans selected for a conversion, in preparation order.
    dependencies : tuple[ParentComputationPlan, ...]
        Direct parent dependencies of an entry; empty for conversion plans.
    """

    target: GenericCharacteristicName
    source: GenericCharacteristicName
    steps: tuple[ComputationStep, ...]
    variant_name: str | None = None
    mode: str = "evaluate"
    domain: tuple[float, float] | None = None
    dependencies: tuple[ParentComputationPlan, ...] = ()
    source_plan: ComputationPlan | None = None
    source_plans: tuple[ComputationPlan, ...] = field(default=(), kw_only=True)
    _cache_key: Hashable | None = field(default=None, repr=False, compare=False)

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
        Both option kinds affect the preparation cache key.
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
    """One role/characteristic dependency selected by its parent's strategy."""

    role: str
    characteristic: str
    domain: tuple[float, float] | None
    plan: ComputationPlan


@dataclass(frozen=True, slots=True)
class _CachedPlan:
    """
    Internal companion to :class:`ComputationPlan` that retains references
    to the actual graph primitives required for execution.

    Attributes
    ----------
    plan : ComputationPlan
        Public representation of the plan.
    loop_method : Method | None
        Loop method when the plan resolves through a single self-loop;
        ``None`` for multi-edge conversion plans.
    edges : tuple[ComputationEdgeMeta, ...]
        Conversion edges along the plan.  Empty when ``loop_method`` is set.
    """

    plan: ComputationPlan
    loop_method: Method[Any, Any] | None
    edges: tuple[ComputationEdgeMeta, ...]
    entry: EntryPlan | None = None
    source_plans: tuple[ComputationPlan, ...] = ()
    request: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _PreparedMethod:
    """Prepared result and its stable, identity-based dependency token."""

    method: FittedComputationMethod[Any, Any]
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
    edge: ComputationEdgeMeta,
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
    edge : ComputationEdgeMeta
        The edge being resolved.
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
    descriptor = edge.options_descriptor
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
    """
    Protocol for strategies that resolve computation methods for characteristics.

    Attributes
    ----------
    enable_caching : bool
        Whether to cache fitted computation methods.
    """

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
    ) -> ComputationPlan:
        """
        Describe how this strategy will compute ``state`` for ``distr``.

        Returns an :class:`ComputationPlan` that lists every step the
        strategy will perform along with the option descriptors it will
        consult at each step.  Implementations are expected to *fix* the
        returned plan internally so that a subsequent call to
        :meth:`query_method` for the same ``(distr, state)`` follows
        the same path even if the strategy makes non-deterministic
        choices.
        """
        ...

    def prepare_plan(self, plan: ComputationPlan, distr: Distribution) -> Method[Any, Any]: ...


class DefaultComputationStrategy:
    """
    Default strategy for resolving characteristic computation methods.

    This strategy first checks for entry methods provided by
    the distribution. If none exists, it walks the characteristic graph
    to find a conversion path from an entry characteristic to the
    target characteristic.

    Parameters
    ----------
    enable_caching : bool, default=False
        If True, cache fitted conversions to avoid repeated fitting.
    computation_defaults : Mapping[str, Any] | None, default=None
        Strategy-level defaults for computation options.  These sit between
        the hardcoded ``ComputationOption.default`` and any per-step caller
        override.  Resolution order (highest priority first):

        1. Per-step caller override (``options`` argument to
           :meth:`query_method`).
        2. ``computation_defaults`` supplied here.
        3. Hardcoded ``ComputationOption.default`` on the descriptor.

        Example::

            strategy = DefaultComputationStrategy(
                enable_caching=True,
                computation_defaults={"max_iter": 100, "limit": 50},
            )

    Attributes
    ----------
    _enable_caching : bool
        Whether caching is enabled.
    _computation_defaults : dict[str, Any]
        Strategy-level computation option defaults.
    _cache : dict
        Cache of fitted computation methods keyed by
        ``(distr_id, edge_id, target, frozen_all_options, input_tokens)`` so that
        different prepared inputs and option sets (both characteristic and computation) produce
        independent cache entries.  Characteristic options affect the
        *meaning* of the result; computation options affect the *accuracy*
        of the fitted callable — both must be part of the key.
    _path_cache : dict
        Cache of conversion routes and plans for complete requests.
        Lets repeated ``query_method`` calls reuse the path produced by a
        previous ``explain_computation_path`` / ``query_method`` and keeps both methods in
        sync for non-deterministic strategies.
    _resolving : dict[int, set[str]]
        Tracking of currently resolving characteristics to detect cycles.
    _char_options_stack : list[dict[str, Any]]
        Stack of characteristic-options dicts, one entry per active
        query_method call.  When a fitter on step N calls
        distribution.query_method(intermediate) recursively, the strategy
        picks up the characteristic options from the top of this stack so
        they are propagated automatically without the fitter needing to
        forward them explicitly.
    """

    def __init__(
        self,
        enable_caching: bool = False,
        computation_defaults: Mapping[str, Any] | None = None,
    ) -> None:
        self._enable_caching = enable_caching
        self._computation_defaults: dict[str, Any] = dict(computation_defaults or {})
        self._cache: dict[
            tuple[
                int,
                int,
                GenericCharacteristicName,
                frozenset[tuple[str, Hashable]],
                tuple[tuple[GenericCharacteristicName, object], ...],
            ],
            _PreparedMethod,
        ] = {}
        self._path_cache: dict[Hashable, _CachedPlan] = {}
        self._resolving: dict[int, set[GenericCharacteristicName]] = {}
        self._char_options_stack: list[dict[str, Any]] = []

    def __deepcopy__(self, memo: dict[int, Any]) -> DefaultComputationStrategy:
        from copy import copy, deepcopy

        cloned = copy(self)
        memo[id(self)] = cloned
        for value, empty in (
            (self._cache, {}),
            (self._path_cache, {}),
            (self._resolving, {}),
            (self._char_options_stack, []),
        ):
            memo[id(value)] = empty

        state = deepcopy(object.__getstate__(self), memo)
        attributes, slots = state if isinstance(state, tuple) else (state, {})
        cloned.__dict__.update(attributes)
        for name, value in slots.items():
            setattr(cloned, name, value)
        return cloned

    @property
    def is_caching_enabled(self) -> bool:
        return self._enable_caching

    # ------------------------------------------------------------------ #
    # Cycle detection helpers
    # ------------------------------------------------------------------ #

    def _push_guard(self, distr: Distribution, state: GenericCharacteristicName) -> None:
        """
        Push a characteristic onto the resolution stack to detect cycles.

        Raises
        ------
        RuntimeError
            If a cycle is detected during resolution.
        """
        # Conversion execution views share the canonical computation identity.
        key = id(distr._computation_identity)
        seen = self._resolving.setdefault(key, set())
        if state in seen:
            raise RuntimeError(
                f"Cycle detected while resolving '{state}'. "
                "Provide at least one entry characteristic in the distribution."
            )
        seen.add(state)

    def _pop_guard(self, distr: Distribution, state: GenericCharacteristicName) -> None:
        """Pop a characteristic from the resolution stack."""
        key = id(distr._computation_identity)
        seen = self._resolving.get(key)
        if seen is not None:
            seen.discard(state)
            if not seen:
                self._resolving.pop(key, None)

    # ------------------------------------------------------------------ #
    # Method picking helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _pick_entry_method(
        state: GenericCharacteristicName,
        methods: Mapping[LabelName, AnalyticalComputation[Any, Any]],
    ) -> tuple[LabelName, AnalyticalComputation[Any, Any]]:
        """
        Pick the first available entry method for a characteristic.

        Raises
        ------
        RuntimeError
            If no labeled entry methods are available for the characteristic.
        """
        try:
            return next(iter(methods.items()))
        except StopIteration as exc:
            raise RuntimeError(
                f"Characteristic '{state}' provides no labeled entry computations."
            ) from exc

    @staticmethod
    def _pick_loop_edge(
        state: GenericCharacteristicName,
        view: RegistryView,
    ) -> EdgeMeta | None:
        """
        Pick the first available self-loop edge for a characteristic in a view.
        """
        loops = view.variants(state, state)
        if not loops:
            return None
        return next(iter(loops.values()))

    @staticmethod
    def _loop_method(loop_edge: EdgeMeta) -> Method[Any, Any]:
        """Return the loop-edge underlying method as a :data:`Method`."""
        return cast(Method[Any, Any], loop_edge.method)

    # ------------------------------------------------------------------ #
    # Plan building (introspection + caching of paths)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _step_for_loop(state: GenericCharacteristicName, loop_edge: EdgeMeta) -> ComputationStep:
        return ComputationStep(
            target=state,
            sources=(state,),
            edge_kind=loop_edge.edge_kind(),
            method_name=getattr(loop_edge.method, "target", state),
            options_descriptor=EdgeOptionsDescriptor(),
        )

    @staticmethod
    def _step_for_edge(edge: ComputationEdgeMeta) -> ComputationStep:
        method = edge.method
        return ComputationStep(
            target=method.target,
            sources=tuple(method.sources),
            edge_kind=edge.edge_kind(),
            method_name=edge.options_descriptor.name or method.target,
            options_descriptor=edge.options_descriptor,
        )

    def _build_plan(
        self,
        distr: Distribution,
        state: GenericCharacteristicName,
        options: StepOptions | None = None,
        *,
        characteristic_options: Mapping[str, Any] | None = None,
        computation_defaults: Mapping[str, Any] | None = None,
        domain: tuple[float, float] | None = None,
        variant_name: LabelName | None = None,
    ) -> _CachedPlan:
        """
        Resolve ``state`` against the registry and build a :class:`_CachedPlan`.

        This method does **not** perform any fitting -- it only chooses the
        loop / conversion path the strategy will use. The request and parent
        plans are cached so execution follows the same choices.
        """
        from pysatl_core.distributions._entry_computations import planning, request_domain

        route_key = (id(distr), state)
        route = self._path_cache.get(route_key)
        # Fitters may ask for an intermediate result prepared by an earlier edge.
        if route is not None and route.loop_method is not None and route.entry is None:
            return route
        domain = request_domain(domain)
        if state == "ppf" and domain is not None and (domain[0] < 0 or domain[1] > 1):
            raise ValueError("PPF domain must be within [0, 1].")
        char = dict(self._char_options_stack[-1] if self._char_options_stack else {})
        char.update(characteristic_options or {})
        comp = self._computation_defaults | dict(computation_defaults or {})
        cache_key = (
            distr._computation_identity,
            state,
            domain,
            variant_name,
            _freeze_options(char),
            _freeze_options(comp),
            tuple(sorted((i, _freeze_options(v.values)) for i, v in (options or {}).items())),
        )
        cached = self._path_cache.get(cache_key)
        if cached is not None:
            return cached
        with planning(distr, state):
            cached = self._select_plan(
                distr, state, options, char, comp, domain, variant_name, route
            )
        cached = replace(
            cached,
            plan=replace(cached.plan, _cache_key=cache_key),
            request={
                "options": {
                    i: ResolvedEdgeOptions(v.descriptor, dict(v.values)) for i, v in options.items()
                }
                if options
                else None,
                "characteristic_options": char,
                "computation_defaults": comp,
            },
        )
        self._path_cache[cache_key] = cached
        self._path_cache[route_key] = cached
        return cached

    def _select_plan(
        self,
        distr: Distribution,
        state: GenericCharacteristicName,
        options: StepOptions | None,
        char: Mapping[str, Any],
        comp: Mapping[str, Any],
        domain: tuple[float, float] | None,
        variant_name: LabelName | None,
        route: _CachedPlan | None,
    ) -> _CachedPlan:
        if not distr.entry_computations:
            raise RuntimeError("Distribution provides no entry computations to ground conversions.")
        registry = characteristic_registry()
        view = registry.view(distr) if state in registry.declared_characteristics else None
        failures = []
        # Direct self-loop hit first. The parent plans of a deferred entry are
        # chosen here, without binding methods or preparing fitters.
        if state in distr.entry_computations:
            try:
                return self._build_entry_plan(
                    distr, state, view, options, char, comp, domain, variant_name
                )
            except RecursionError:
                raise
            except RuntimeError as exc:
                failures.append(str(exc))
        # Otherwise: try each loop characteristic as a source.
        if view is not None and variant_name is None:
            from pysatl_core.distributions._entry_computations import source_domains

            for src in distr.entry_computations:
                if src == state or not view.variants(src, src):
                    continue
                path = (
                    route.edges
                    if route and route.plan.source == src
                    else view.find_path(src, state)
                )
                if not path:
                    continue
                try:
                    domains = source_domains(distr, tuple(path), domain, options, char, comp)
                    known: set[str] = set()
                    sources = []
                    for edge in path:
                        for source in edge.method.sources:
                            if source not in known:
                                sources.append(
                                    self.explain_computation_path(
                                        source,
                                        distr,
                                        characteristic_options=char,
                                        computation_defaults=comp,
                                        domain=domains.get(source),
                                    )
                                )
                                known.add(source)
                        known.add(edge.method.target)
                    source_plans = tuple(sources)
                    source_plan = next(p for p in source_plans if p.target == src)
                    steps = tuple(self._step_for_edge(edge) for edge in path)
                    return _CachedPlan(
                        plan=ComputationPlan(
                            target=state,
                            source=src,
                            steps=steps,
                            variant_name=source_plan.variant_name,
                            mode=source_plan.mode,
                            domain=domain,
                            source_plan=source_plan,
                            source_plans=source_plans,
                        ),
                        loop_method=None,
                        edges=tuple(path),
                        source_plans=source_plans,
                    )
                except RecursionError:
                    raise
                except RuntimeError as exc:
                    failures.append(str(exc))
        raise RuntimeError(
            f"No applicable plan for '{state}' from entry_computations. {'; '.join(failures)}"
        )

    def _plan_parent(
        self, distr: Distribution, parent: Distribution, state: str, **request: Any
    ) -> ComputationPlan:
        return distr.computation_policy.plan_parent(parent, state, **request)

    def _prepare_parent(
        self, distr: Distribution, parent: Distribution, plan: ComputationPlan
    ) -> Any:
        return distr.computation_policy.prepare_parent(parent, plan)

    def _build_entry_plan(
        self,
        distr: Distribution,
        state: str,
        view: RegistryView | None,
        options: StepOptions | None,
        char: Mapping[str, Any],
        comp: Mapping[str, Any],
        domain: tuple[float, float] | None,
        variant_name: str | None,
    ) -> _CachedPlan:
        from pysatl_core.distributions._entry_computations import plan_entry

        methods = distr.entry_computations[state]
        default, _ = self._pick_entry_method(state, methods)
        if view is not None:
            edge = self._pick_loop_edge(state, view)
            default = next(
                (name for name, loop in view.variants(state, state).items() if loop is edge),
                default,
            )
        names = (
            (variant_name,)
            if variant_name is not None
            else tuple(
                dict.fromkeys(
                    (*distr.computation_policy.preferred_variants.get(state, ()), default, *methods)
                )
            )
        )
        failures = []
        for name in names:
            if name not in methods:
                continue
            try:
                entry = plan_entry(
                    distr,
                    methods[name],
                    domain,
                    options,
                    char,
                    comp,
                    parent_planner=self._plan_parent,
                )
            except RecursionError:
                raise
            except RuntimeError as exc:
                failures.append(str(exc))
                continue
            loop = view.variants(state, state).get(name) if view is not None else None
            step = (
                self._step_for_loop(state, loop)
                if loop is not None
                else ComputationStep(state, (state,), "entry_loop", name)
            )
            step = replace(step, method_name=name, options_descriptor=entry.descriptor)
            return _CachedPlan(
                plan=ComputationPlan(
                    state,
                    state,
                    (step,),
                    name,
                    entry.spec.mode if entry.spec else "evaluate",
                    entry.domain,
                    tuple(p for _, p in entry.parents),
                ),
                loop_method=self._loop_method(loop) if loop is not None else methods[name],
                edges=(),
                entry=entry,
            )
        raise RuntimeError("; ".join(failures) or f"No applicable entry variant for '{state}'.")

    def prepare_plan(self, plan: ComputationPlan, distr: Distribution) -> Method[Any, Any]:
        """Prepare the exact plan previously selected by this strategy."""
        cached = self._path_cache.get(plan._cache_key)
        if cached is None or cached.plan is not plan:
            raise ValueError("Plan was not produced by this strategy for this snapshot.")
        return self._execute_plan(distr, cached, **cached.request)

    def _prepare_entry(self, distr: Distribution, cached: _CachedPlan) -> Method[Any, Any]:
        from pysatl_core.distributions._entry_computations import MethodIdentity, prepare_entry

        entry = cached.entry
        assert entry is not None and entry.spec is not None
        sources: dict[str, dict[str, Method[Any, Any]]] = {}
        for parent, dependency in entry.parents:
            sources.setdefault(dependency.role, {})[dependency.characteristic] = (
                self._prepare_parent(distr, parent, dependency.plan)
            )
        inputs = (
            ("_distribution", distr._computation_identity),
            ("_domain", entry.domain),
        ) + tuple(
            (f"{role}:{characteristic}", MethodIdentity(method))
            for role, methods in sources.items()
            for characteristic, method in methods.items()
        )
        key = (
            id(distr),
            id(entry.spec),
            cached.plan.target,
            _freeze_options(entry.options),
            inputs,
        )
        reuse = self._enable_caching or entry.spec.mode == "evaluate"
        prepared = self._cache.get(key) if reuse else None
        if prepared is None:
            prepared = _PreparedMethod(prepare_entry(distr, entry, sources))
            if reuse:
                self._cache[key] = prepared
        return prepared.method

    def _inject_method(
        self,
        distr: Distribution,
        method: Method[Any, Any],
        domain: tuple[float, float] | None = None,
    ) -> _CachedPlan:
        """Expose a prepared source to the existing distribution-based fitters."""
        key = (id(distr), method.target)
        return _CachedPlan(
            ComputationPlan(
                method.target,
                method.target,
                (ComputationStep(method.target, (method.target,), "entry_loop", method.target),),
                domain=domain,
                _cache_key=key,
            ),
            method,
            (),
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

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
        """
        Describe and pin the plan that :meth:`query_method` will follow.

        The returned :class:`ComputationPlan` lists every step (loop or
        conversion edge) and the :class:`EdgeOptionsDescriptor` consulted at
        that step.  The plan is cached per distribution, target and request options, so a
        subsequent :meth:`query_method` call goes through the very same
        edges -- this matters for non-deterministic strategy variants
        and is also what allows the second call to skip the BFS pass.
        """
        return self._build_plan(
            distr,
            state,
            options,
            characteristic_options=characteristic_options,
            computation_defaults=computation_defaults,
            domain=domain,
            variant_name=variant_name,
        ).plan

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
        """
        Resolve a computation method for the target characteristic.

        Resolution order:
        1. Cached fitted method (if caching enabled)
        2. Entry method for non-registry characteristics
        3. First self-loop from the registry view
        4. Conversion path from loop characteristics via the graph

        Parameters
        ----------
        state : str
            Target characteristic name (e.g., "pdf", "cdf").
        distr : Distribution
            Distribution to compute the characteristic for.
        options : StepOptions | None, default=None
            Per-step options built via
            :meth:`ComputationPlan.with_options`.  Each key is a 0-based
            step index and each value is a :class:`ResolvedEdgeOptions`
            produced by :meth:`EdgeOptionsDescriptor.with_values`.
            When ``None``, every edge uses its declared defaults.
        characteristic_options : Mapping[str, Any] | None, default=None
            Shared characteristic options broadcast to **every step** that
            declares a matching :class:`CharacteristicOption`.  These are
            intrinsic to the characteristic (e.g. ``eps``, ``x0`` for PPF)
            and affect the *meaning* of the result.  Per-step overrides in
            ``options`` take precedence over this dict; the dict takes
            precedence over the hardcoded ``CharacteristicOption.default``.
        computation_defaults : Mapping[str, Any] | None, default=None
            Per-call computation option defaults.  These override the
            strategy-level ``computation_defaults`` set at construction time
            and the hardcoded ``ComputationOption.default``, but are
            overridden by per-step values in ``options``.

        Returns
        -------
        Method
            Callable that computes the characteristic.

        Raises
        ------
        RuntimeError
            If no entry computation exists, no conversion path is found,
            or a cycle is detected.
        """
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

    def _conversion_distribution(
        self,
        distr: Distribution,
        method: ComputationMethodUnion,
        sources: Mapping[str, tuple[ComputationPlan, Method[Any, Any]]],
    ) -> Distribution:
        from pysatl_core.distributions._computation_inputs import bind_computation_inputs
        from pysatl_core.distributions.computations.computation import EvaluatorMethod

        return (
            bind_computation_inputs(distr, sources)
            if isinstance(method, EvaluatorMethod)
            else distr
        )

    def _execute_plan(
        self,
        distr: Distribution,
        cached_plan: _CachedPlan,
        options: StepOptions | None = None,
        *,
        characteristic_options: Mapping[str, Any] | None = None,
        computation_defaults: Mapping[str, Any] | None = None,
    ) -> Method[Any, Any]:
        state = cached_plan.plan.target

        if cached_plan.loop_method is not None:
            if cached_plan.entry is not None and cached_plan.entry.spec is not None:
                self._push_guard(distr, state)
                try:
                    return self._prepare_entry(distr, cached_plan)
                finally:
                    self._pop_guard(distr, state)
            return cached_plan.loop_method

        # Merge computation defaults: call-level overrides strategy-level.
        effective_comp_defaults: dict[str, Any] = dict(self._computation_defaults)
        if computation_defaults:
            effective_comp_defaults.update(computation_defaults)

        inherited_char_options: dict[str, Any] = {}
        if characteristic_options:
            inherited_char_options.update(characteristic_options)
        effective_char_options: Mapping[str, Any] = inherited_char_options

        self._push_guard(distr, state)
        self._char_options_stack.append(dict(effective_char_options))
        injected_keys: list[tuple[int, GenericCharacteristicName]] = []
        previous_plans: dict[tuple[int, GenericCharacteristicName], _CachedPlan | None] = {}
        try:
            last_fitted: FittedComputationMethod[Any, Any] | None = None
            prepared_inputs: dict[GenericCharacteristicName, object] = {}
            selected_sources: dict[str, tuple[ComputationPlan, Method[Any, Any]]] = {}
            from pysatl_core.distributions._entry_computations import MethodIdentity, bounded_input

            for source in cached_plan.source_plans:
                source_method = self.prepare_plan(source, distr)
                prepared_inputs[source.target] = (
                    distr._computation_identity,
                    MethodIdentity(source_method),
                )
                source_key = (id(distr), source.target)
                previous_plans.setdefault(source_key, self._path_cache.get(source_key))
                bound_source = bounded_input(distr, source_method)
                selected_sources[source.target] = (source, bound_source)
                self._path_cache[source_key] = self._inject_method(
                    distr, bound_source, source.domain
                )
                injected_keys.append(source_key)
            for step_idx, edge in enumerate(cached_plan.edges):
                method = edge.method

                char_resolved, comp_resolved = _resolve_step_options(
                    edge,
                    step_idx,
                    options,
                    effective_char_options,
                    effective_comp_defaults,
                )

                all_resolved = {**char_resolved, **comp_resolved}
                cache_key = (
                    id(distr),
                    id(edge),
                    method.target,
                    _freeze_options(all_resolved),
                    tuple(
                        (source, prepared_inputs[source])
                        for source in method.sources
                        if source in prepared_inputs
                    ),
                )
                prepared = self._cache.get(cache_key) if self._enable_caching else None
                if prepared is None:
                    execution_distribution = self._conversion_distribution(
                        distr,
                        method,
                        {source: selected_sources[source] for source in method.sources},
                    )
                    prepared = _PreparedMethod(
                        method.prepare(execution_distribution, **all_resolved)
                    )
                    if self._enable_caching and method.cacheable:
                        self._cache[cache_key] = prepared

                # Cache hits retain their token; fresh preparations (including
                # evaluators) get a new one. Keys retain the token itself, so
                # dependency identity cannot be confused by object-id reuse.
                prepared_inputs[method.target] = prepared.token
                fitted = prepared.method
                last_fitted = fitted

                # Expose the fitted result as a loop plan for the intermediate
                # target so that fitters on subsequent edges can retrieve it
                # via distribution.query_method(method.target).
                intermediate_key = (id(distr), method.target)
                previous_plans.setdefault(intermediate_key, self._path_cache.get(intermediate_key))
                self._path_cache[intermediate_key] = _CachedPlan(
                    plan=ComputationPlan(
                        target=method.target,
                        _cache_key=intermediate_key,
                        source=method.target,
                        steps=(
                            ComputationStep(
                                target=method.target,
                                sources=(method.target,),
                                edge_kind="entry_loop",
                                method_name=method.target,
                            ),
                        ),
                    ),
                    loop_method=fitted,
                    edges=(),
                )
                selected_sources[method.target] = (self._path_cache[intermediate_key].plan, fitted)
                injected_keys.append(intermediate_key)

            if last_fitted is None:
                raise RuntimeError(f"Empty path when resolving '{state}'.")
            return last_fitted
        finally:
            # Remove the temporary loop plans injected for intermediate targets.
            # Placed in finally to ensure cleanup even if fitting raises.
            for key in injected_keys:
                previous = previous_plans[key]
                if previous is None:
                    self._path_cache.pop(key, None)
                else:
                    self._path_cache[key] = previous
            self._char_options_stack.pop()
            self._pop_guard(distr, state)


class SamplingStrategy(Protocol):
    """Protocol for strategies that generate samples from distributions."""

    def sample(self, n: int, distr: Distribution, **options: Any) -> NumericArray: ...
