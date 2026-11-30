"""Per-method source bindings for prepared conversion callbacks."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pysatl_core.distributions.computations.options import StepOptions
    from pysatl_core.distributions.distribution import Distribution
    from pysatl_core.distributions.strategies import ComputationPlan, ComputationStrategy
    from pysatl_core.types import Method


@dataclass(frozen=True)
class _BoundSourcesStrategy:
    delegate: ComputationStrategy
    sources: Mapping[str, tuple[ComputationPlan, Method[Any, Any]]]

    def __deepcopy__(self, memo: dict[int, Any]) -> _BoundSourcesStrategy:
        return self

    def _selected_source(
        self, state: str, options: StepOptions | None, request: Mapping[str, Any]
    ) -> tuple[ComputationPlan, Method[Any, Any]] | None:
        source = self.sources.get(state)
        if source is None or options is not None:
            return None
        if any(value is not None for name, value in request.items() if name != "variant_name"):
            return None
        variant = request.get("variant_name")
        plan = source[0]
        if variant is not None and not (
            plan.source == plan.target and variant == plan.variant_name
        ):
            return None
        return source

    def query_method(
        self, state: str, distr: Distribution, options: StepOptions | None = None, **request: Any
    ) -> Method[Any, Any]:
        source = self._selected_source(state, options, request)
        if source is not None:
            return source[1]
        # A new request uses the execution view, outside the canonical node's
        # temporary source bindings during preparation.
        return self.delegate.query_method(state, distr, options, **request)

    def explain_computation_path(
        self, state: str, distr: Distribution, options: StepOptions | None = None, **request: Any
    ) -> ComputationPlan:
        source = self._selected_source(state, options, request)
        if source is not None:
            return source[0]
        return self.delegate.explain_computation_path(state, distr, options, **request)

    def prepare_plan(self, plan: ComputationPlan, distr: Distribution) -> Method[Any, Any]:
        if distr.computation_strategy is not self:
            return self.delegate.prepare_plan(plan, distr)
        source = self.sources.get(plan.target)
        if source is not None and source[0] is plan:
            return source[1]
        return self.delegate.prepare_plan(plan, distr)


def bind_computation_inputs(
    distribution: Distribution,
    sources: Mapping[str, tuple[ComputationPlan, Method[Any, Any]]],
    *,
    strategy: ComputationStrategy,
) -> Distribution:
    """Keep distribution metadata and type while pinning declared input methods.

    The copied distribution has no separate planning cache. Its strategy returns
    the captured methods and plans for lookups without new request options and
    for the selected named entry. Explicit changes and unrelated requests use
    the strategy that prepared this conversion. Parent delegation is unchanged.
    """
    from pysatl_core.transformations.transformation_method import rebind_entry_computations

    bound = copy(distribution)
    bound._computation_strategy = _BoundSourcesStrategy(strategy, MappingProxyType(dict(sources)))
    # A callback may retain only an entry callable. That callable must retain
    # its temporary context; canonical entry adapters still use weak owners.
    bound._entry_computations = rebind_entry_computations(
        distribution.entry_computations, bound, keep_owner_alive=True
    )
    return bound
