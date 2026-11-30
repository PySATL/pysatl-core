"""Planning and preparation of distribution-provided entry variants."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import isfinite, isnan
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np

from pysatl_core.distributions.computations.computation import (
    EvaluatorMethod,
    FittedComputationMethod,
    FitterMethod,
    Method,
)
from pysatl_core.distributions.computations.options import EdgeOptionsDescriptor
from pysatl_core.distributions.support import ContinuousSupport, ExplicitTableDiscreteSupport
from pysatl_core.types import TransformationMethodSpec

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pysatl_core.distributions.computations.options import StepOptions
    from pysatl_core.distributions.distribution import Distribution
    from pysatl_core.distributions.registry.graph_primitives import ComputationEdgeMeta
    from pysatl_core.distributions.strategies import ComputationPlan, ParentComputationPlan


_planning: ContextVar[tuple[tuple[object, str], ...]] = ContextVar("entry_planning", default=())


@contextmanager
def planning(distribution: Distribution, state: str) -> Iterator[None]:
    """Track dependency recursion across parent strategies during planning."""
    key = (distribution._computation_identity, state)
    stack = _planning.get()
    if key in stack:
        raise RecursionError(f"Cycle detected while planning '{state}'.")
    token = _planning.set(stack + (key,))
    try:
        yield
    finally:
        _planning.reset(token)


def request_domain(domain: tuple[float, float] | None) -> tuple[float, float] | None:
    if domain is None:
        return None
    if len(domain) != 2:
        raise ValueError("domain must have two endpoints.")
    left, right = map(float, domain)
    if isnan(left) or isnan(right) or left > right:
        raise ValueError("domain must be ordered and cannot contain NaN.")
    return left, right


def support_domain(distribution: Distribution) -> tuple[float, float] | None:
    support = distribution.support
    if isinstance(support, ContinuousSupport):
        return float(support.left), float(support.right)
    if isinstance(support, ExplicitTableDiscreteSupport):
        points = np.asarray(support.points, dtype=float)
        return float(points.min()), float(points.max())
    return None


@dataclass(frozen=True, slots=True)
class EntryPlan:
    spec: TransformationMethodSpec[Any, Any] | None
    domain: tuple[float, float] | None
    descriptor: EdgeOptionsDescriptor
    options: dict[str, Any]
    parents: tuple[tuple[Distribution, ParentComputationPlan], ...] = ()


class _ParentPlanner(Protocol):
    def __call__(
        self, distr: Distribution, parent: Distribution, state: str, **request: Any
    ) -> ComputationPlan: ...


def plan_entry(
    distribution: Distribution,
    method: Method[Any, Any],
    domain: tuple[float, float] | None,
    options: StepOptions | None,
    characteristic_options: Mapping[str, Any],
    computation_defaults: Mapping[str, Any],
    *,
    parent_planner: _ParentPlanner,
) -> EntryPlan:
    from pysatl_core.distributions.strategies import ParentComputationPlan, _resolve_option_group
    from pysatl_core.transformations.transformation_method import TransformationMethod

    spec = method.spec if isinstance(method, TransformationMethod) else None
    if spec is None:
        return EntryPlan(None, domain, EdgeOptionsDescriptor(), {})
    if spec.requires_finite_domain:
        domain = domain or ((0.0, 1.0) if method.target == "ppf" else support_domain(distribution))
        if domain is None or not all(isfinite(v) for v in domain) or domain[0] >= domain[1]:
            raise RuntimeError(f"Variant '{spec.variant_name}' needs a known finite domain.")
    if spec.coverage is not None:
        required = domain or support_domain(distribution)
        if required is None or required[0] < spec.coverage[0] or required[1] > spec.coverage[1]:
            raise RuntimeError(f"Variant '{spec.variant_name}' does not cover the required domain.")
        domain = required
    descriptor = spec.options_descriptor or EdgeOptionsDescriptor()
    per_step = options[0].values if options and 0 in options else {}
    effective = _resolve_option_group(
        descriptor.characteristic_options,
        per_step,
        characteristic_options,
        option_kind="Characteristic",
    ) | _resolve_option_group(
        descriptor.computation_options, per_step, computation_defaults, option_kind="Computation"
    )
    parents = []
    requirements = cast("Mapping[str, tuple[str, ...]]", spec.source_requirements)
    for role, characteristics in requirements.items():
        parent = distribution.bases[role]
        for characteristic in characteristics:
            needed = (
                spec.dependency_domains(distribution.operation_state, domain, role, characteristic)
                if spec.dependency_domains
                else domain
            )
            request: dict[str, Any] = {
                "domain": needed,
                "characteristic_options": characteristic_options,
                "computation_defaults": computation_defaults,
            }
            if spec.dependency_options is not None:
                request.update(
                    spec.dependency_options(
                        distribution.operation_state, domain, role, characteristic, effective
                    )
                )
            parent_plan = parent_planner(distribution, parent, characteristic, **request)
            needed = request_domain(request.get("domain"))
            if (
                needed is not None
                and parent_plan.domain is not None
                and (parent_plan.domain[0] > needed[0] or parent_plan.domain[1] < needed[1])
            ):
                raise RuntimeError("The parent strategy returned insufficient domain coverage.")
            parents.append(
                (
                    parent,
                    ParentComputationPlan(role, characteristic, parent_plan.domain, parent_plan),
                )
            )
    return EntryPlan(spec, domain, descriptor, effective, tuple(parents))


def prepare_entry(
    distribution: Distribution, entry: EntryPlan, sources: dict[str, dict[str, Method[Any, Any]]]
) -> FittedComputationMethod[Any, Any]:
    spec = entry.spec
    assert spec is not None
    result = spec.factory(distribution.operation_state, sources)
    if spec.mode == "fit":
        if not isinstance(result, FitterMethod):
            raise TypeError("A fit factory must return FitterMethod.")
        fitted = result.prepare(distribution, domain=entry.domain, **entry.options)

        def checked(*args: Any, **options: Any) -> Any:
            if entry.domain is not None and (args or "data" in options):
                values = np.asarray(args[0] if args else options["data"], dtype=float)
                if np.any(
                    ~np.isfinite(values) | (values < entry.domain[0]) | (values > entry.domain[1])
                ):
                    raise ValueError(f"Argument lies outside prepared domain {entry.domain}.")
            return fitted(*args, **options)

        return FittedComputationMethod(fitted.target, fitted.sources, checked)
    if isinstance(result, EvaluatorMethod):
        return result.prepare(distribution, **entry.options)
    if isinstance(result, FitterMethod):
        raise TypeError("An evaluate factory cannot return FitterMethod.")

    def evaluate(*args: Any, **options: Any) -> Any:
        return result(*args, **(entry.options | options))

    return FittedComputationMethod(spec.target or "", (), evaluate)


def source_domains(
    distribution: Distribution,
    edges: tuple[ComputationEdgeMeta, ...],
    domain: tuple[float, float] | None,
    options: StepOptions | None,
    characteristic_options: Mapping[str, Any],
    computation_defaults: Mapping[str, Any],
) -> dict[str, tuple[float, float] | None]:
    """Propagate coverage requirements declared by the selected conversions."""
    from pysatl_core.distributions.strategies import _resolve_step_options

    domains = {edges[-1].method.target: domain}
    for index in range(len(edges) - 1, -1, -1):
        edge = edges[index]
        char, comp = _resolve_step_options(
            edge, index, options, characteristic_options, computation_defaults
        )
        needed = domains.get(edge.method.target)
        requirements = (
            edge.method.source_domains(distribution, needed, char | comp)
            if edge.method.source_domains is not None
            else {}
        )
        for source in edge.method.sources:
            required = requirements.get(source)
            if source in domains:
                existing = domains[source]
                required = (
                    None
                    if existing is None or required is None
                    else (min(existing[0], required[0]), max(existing[1], required[1]))
                )
            domains[source] = required
    return domains


def bounded_input(distribution: Distribution, method: Method[Any, Any]) -> Method[Any, Any]:
    """Supply exact support boundaries to numerical consumers of fitted sources."""
    support = distribution.support
    if method.target not in {"pdf", "cdf"} or not isinstance(support, ContinuousSupport):
        return method

    def evaluate(data: Any, /, **options: Any) -> Any:
        array = np.asarray(data, dtype=float)
        flat = array.reshape(-1)
        outside = (flat < support.left) | (flat > support.right)
        if not np.any(outside):
            return method(data, **options)
        result = np.zeros(flat.shape, dtype=float)
        if method.target == "cdf":
            result[flat > support.right] = 1.0
        if np.any(~outside):
            result[~outside] = np.asarray(method(flat[~outside], **options)).reshape(-1)
        return result.reshape(array.shape)

    return FittedComputationMethod(method.target, (), evaluate)


@dataclass(frozen=True)
class MethodIdentity:
    """Keep arbitrary parent callables as identity-based dependency keys."""

    method: Method[Any, Any]

    def __hash__(self) -> int:
        return id(self.method)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, MethodIdentity) and self.method is other.method
