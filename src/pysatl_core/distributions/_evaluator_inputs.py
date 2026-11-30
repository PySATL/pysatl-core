"""Per-method bindings used by deferred conversion evaluators."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pysatl_core.distributions.distribution import Distribution
    from pysatl_core.distributions.strategies import ComputationPlan
    from pysatl_core.types import Method


@dataclass(frozen=True)
class _BoundSourcesStrategy:
    distribution: Distribution
    sources: Mapping[str, tuple[ComputationPlan, Method[Any, Any]]]

    def __deepcopy__(self, memo: dict[int, Any]) -> _BoundSourcesStrategy:
        return self

    def query_method(
        self, state: str, distr: Distribution, *args: Any, **request: Any
    ) -> Method[Any, Any]:
        if state in self.sources:
            return self.sources[state][1]
        return self.distribution.query_method(state, *args, **request)

    def explain_computation_path(
        self, state: str, distr: Distribution, *args: Any, **request: Any
    ) -> ComputationPlan:
        if state in self.sources:
            return self.sources[state][0]
        return self.distribution.explain_computation_path(state, *args, **request)

    def prepare_plan(self, plan: ComputationPlan, distr: Distribution) -> Method[Any, Any]:
        source = self.sources.get(plan.target)
        if source is not None and source[0] is plan:
            return source[1]
        return self.distribution.computation_strategy.prepare_plan(plan, self.distribution)


def bind_evaluator_inputs(
    distribution: Distribution,
    sources: Mapping[str, tuple[ComputationPlan, Method[Any, Any]]],
) -> Distribution:
    """Keep distribution metadata and type while pinning declared input methods.

    The copied distribution has no separate planning cache. Its strategy returns
    the captured methods and plans, and delegates unrelated requests to the owner.
    """
    bound = copy(distribution)
    bound._computation_strategy = _BoundSourcesStrategy(
        distribution, MappingProxyType(dict(sources))
    )
    return bound
