"""Rules for forwarding dependency requests between computation strategies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pysatl_core.distributions.distribution import Distribution
    from pysatl_core.distributions.strategies import ComputationPlan


@dataclass(frozen=True)
class ComputationPolicy:
    """Immutable preferences for own variants and a proxy to parent strategies.

    Subclasses may override ``plan_parent`` to alter forwarded requests, and
    ``prepare_parent`` to dispatch preparation of the exact returned plan.
    Selection, applicability checks and caches belong to each strategy.
    """

    preferred_variants: Mapping[str, Sequence[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "preferred_variants",
            MappingProxyType(
                {target: tuple(names) for target, names in self.preferred_variants.items()}
            ),
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> ComputationPolicy:
        return self

    def plan_parent(
        self, parent: Distribution, characteristic: str, **request: Any
    ) -> ComputationPlan:
        return parent.computation_strategy.explain_computation_path(
            characteristic, parent, **request
        )

    def prepare_parent(self, parent: Distribution, plan: ComputationPlan) -> Any:
        return parent.computation_strategy.prepare_plan(plan, parent)


DEFAULT_COMPUTATION_POLICY = ComputationPolicy()
