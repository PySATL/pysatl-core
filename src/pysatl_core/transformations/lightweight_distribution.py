"""
Lightweight distribution snapshot for transformation pipelines.

The snapshot keeps only metadata required by transformations and
strategies, while avoiding strong references to full parent
distribution objects.
"""

from __future__ import annotations

__author__ = "Leonid Elkin"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from pysatl_core.distributions.computations.computation import AnalyticalComputation
from pysatl_core.distributions.distribution import _KEEP, Distribution
from pysatl_core.distributions.strategies import (
    ComputationStrategy,
    SamplingStrategy,
)
from pysatl_core.types import (
    DistributionType,
    GenericCharacteristicName,
    LabelName,
    NormalizedTransformationMethodSpecsMap,
    ParentRole,
    TransformationName,
)

if TYPE_CHECKING:
    from pysatl_core.distributions.policies import ComputationPolicy
    from pysatl_core.distributions.support import Support


class LightweightDistribution(Distribution):
    """
    Lightweight ``Distribution`` implementation for transformation internals.

    Parameters
    ----------
    distribution_type : DistributionType
        Type descriptor of the distribution.
    entry_computations : Mapping[
        GenericCharacteristicName,
        (
            AnalyticalComputation[Any, Any]
            | Mapping[LabelName, AnalyticalComputation[Any, Any]]
        ),
    ]
        Labeled characteristic methods exposed by the snapshot.
    support : Support | None, optional
        Support metadata copied from the source distribution.
    sampling_strategy : SamplingStrategy | None, optional
        Sampling strategy attached to the snapshot.
    computation_strategy : ComputationStrategy | None, optional
        Computation strategy attached to the snapshot.
    bases : Mapping[ParentRole, LightweightDistribution] | None, optional
        Lightweight base snapshots for chained transformations.
    """

    def __init__(
        self,
        *,
        distribution_type: DistributionType,
        entry_computations: Mapping[
            GenericCharacteristicName,
            (AnalyticalComputation[Any, Any] | Mapping[LabelName, AnalyticalComputation[Any, Any]]),
        ],
        support: Support | None = None,
        sampling_strategy: SamplingStrategy | None = None,
        computation_strategy: ComputationStrategy | None = None,
        bases: Mapping[ParentRole, LightweightDistribution] | None = None,
        method_specs: NormalizedTransformationMethodSpecsMap | None = None,
        transformation_name: TransformationName | None = None,
        operation_state: Any = None,
        computation_policy: ComputationPolicy | None = None,
    ) -> None:
        self._bases = MappingProxyType(dict(bases or {}))
        self._method_specs = method_specs or MappingProxyType({})
        self._transformation_name = transformation_name
        self._operation_state = operation_state
        if self._method_specs:
            from pysatl_core.transformations.transformation_method import TransformationMethod

            entry_computations = {
                target: {
                    name: TransformationMethod(
                        spec=spec, owner=self, transformation=transformation_name
                    )
                    for name, spec in variants.items()
                }
                for target, variants in self._method_specs.items()
            }
        super().__init__(
            distribution_type=distribution_type,
            entry_computations=entry_computations,
            support=support,
            sampling_strategy=sampling_strategy,
            computation_strategy=computation_strategy,
        )
        if computation_policy is not None:
            self._computation_policy = computation_policy

    @classmethod
    def from_distribution(cls, distribution: Distribution) -> LightweightDistribution:
        """
        Build a lightweight snapshot from an arbitrary distribution.

        The method copies only strategy-relevant fields and recursively
        snapshots known bases when the source distribution exposes them.

        Parameters
        ----------
        distribution : Distribution
            Source distribution.

        Returns
        -------
        LightweightDistribution
            Lightweight snapshot compatible with ``Distribution``.
        """
        if isinstance(distribution, cls):
            return distribution
        return cls._from_distribution(distribution, memo={})

    @classmethod
    def _from_distribution(
        cls,
        distribution: Distribution,
        memo: dict[int, LightweightDistribution],
    ) -> LightweightDistribution:
        """
        Internal recursive snapshot builder with memoization.
        """
        if isinstance(distribution, cls):
            return distribution

        distribution_id = id(distribution)
        cached = memo.get(distribution_id)
        if cached is not None:
            return cached

        snapshot = cls(
            distribution_type=distribution.distribution_type,
            entry_computations=distribution.entry_computations,
            support=distribution.support,
            sampling_strategy=distribution.sampling_strategy,
            computation_strategy=distribution.computation_strategy,
            bases=getattr(distribution, "bases", {}),
            method_specs=getattr(distribution, "method_specs", None),
            transformation_name=getattr(distribution, "transformation_name", None),
            operation_state=getattr(distribution, "operation_state", None),
            computation_policy=getattr(distribution, "computation_policy", None),
        )
        memo[distribution_id] = snapshot
        snapshot._bases = MappingProxyType(cls._collect_bases(distribution, memo))
        return snapshot

    @classmethod
    def _collect_bases(
        cls,
        distribution: Distribution,
        memo: dict[int, LightweightDistribution],
    ) -> dict[ParentRole, LightweightDistribution]:
        """
        Recursively collect known base distributions for transformation chains.
        """
        maybe_bases = getattr(distribution, "bases", None)
        if not isinstance(maybe_bases, Mapping):
            return {}

        bases: dict[ParentRole, LightweightDistribution] = {}
        for role, base in maybe_bases.items():
            if isinstance(base, Distribution):
                bases[role] = cls._from_distribution(base, memo)
        return bases

    @property
    def bases(self) -> Mapping[ParentRole, Distribution]:
        """Get lightweight base snapshots grouped by role."""
        return self._bases

    @property
    def parent_roles(self) -> tuple[ParentRole, ...]:
        return tuple(self._bases)

    @property
    def transformation_name(self) -> TransformationName | None:
        return self._transformation_name

    @property
    def method_specs(self) -> NormalizedTransformationMethodSpecsMap:
        return self._method_specs

    @property
    def operation_state(self) -> Any:
        return self._operation_state

    def _clone_with_strategies(
        self,
        *,
        sampling_strategy: SamplingStrategy | None | object = _KEEP,
        computation_strategy: ComputationStrategy | None | object = _KEEP,
    ) -> LightweightDistribution:
        """Return a copy of the snapshot with updated strategies."""
        return LightweightDistribution(
            distribution_type=self.distribution_type,
            entry_computations=self.entry_computations,
            support=self.support,
            sampling_strategy=self._new_sampling_strategy(sampling_strategy),
            computation_strategy=self._new_computation_strategy(computation_strategy),
            bases=self._bases,
            method_specs=self._method_specs,
            transformation_name=self.transformation_name,
            operation_state=self._operation_state,
            computation_policy=self.computation_policy,
        )


__all__ = [
    "LightweightDistribution",
]
