"""
Base classes for transformed distributions.

This module introduces the first architectural layer for derived
probability distributions produced by transformations. The goal is to
keep them fully compatible with the existing :class:`Distribution`
protocol and computation graph while still preserving transformation
metadata.
"""

from __future__ import annotations

__author__ = "Leonid Elkin"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from abc import abstractmethod
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from pysatl_core.distributions.computations.computation import AnalyticalComputation
from pysatl_core.distributions.distribution import _KEEP, Distribution
from pysatl_core.distributions.strategies import (
    ComputationStrategy,
    SamplingStrategy,
)
from pysatl_core.transformations.lightweight_distribution import LightweightDistribution
from pysatl_core.transformations.operators_mixin import TransformationOperatorsMixin
from pysatl_core.transformations.transformation_method import TransformationMethod
from pysatl_core.types import (
    DistributionType,
    GenericCharacteristicName,
    LabelName,
    NormalizedTransformationMethodSpecsMap,
    ParentRole,
    TransformationMethodSpecsMap,
    TransformationName,
)

if TYPE_CHECKING:
    from pysatl_core.distributions.policies import ComputationPolicy
    from pysatl_core.distributions.support import Support
    from pysatl_core.transformations.approximations.approximation import (
        CharacteristicApproximationMethod,
    )


class DerivedDistribution(TransformationOperatorsMixin, Distribution):
    """
    Base class for distributions obtained from one or more parents.

    Parameters
    ----------
    distribution_type : DistributionType
        Type descriptor of the derived distribution.
    bases : Mapping[ParentRole, Distribution]
        Parent distributions participating in the transformation.
        Internally, they are stored as lightweight snapshots to avoid
        retaining full parent distribution objects.
    entry_computations : Mapping[
        GenericCharacteristicName,
        (
            AnalyticalComputation[Any, Any]
            | Mapping[LabelName, AnalyticalComputation[Any, Any]]
        ),
    ]
        Derived characteristic methods exposed by the transformation.
        Presence means a transformation method can start computation for
        this characteristic. The complete chain may be numerical.
    transformation_name : TransformationName
        Logical name of the transformation.
    support : Support | None, optional
        Support of the transformed distribution.
    sampling_strategy : SamplingStrategy | None, optional
        Strategy used to generate random samples.
    computation_strategy : ComputationStrategy | None, optional
        Strategy used to resolve characteristics.
    """

    def __init__(
        self,
        *,
        distribution_type: DistributionType,
        bases: Mapping[ParentRole, Distribution],
        entry_computations: Mapping[
            GenericCharacteristicName,
            (AnalyticalComputation[Any, Any] | Mapping[LabelName, AnalyticalComputation[Any, Any]]),
        ],
        transformation_name: TransformationName,
        support: Support | None = None,
        sampling_strategy: SamplingStrategy | None = None,
        computation_strategy: ComputationStrategy | None = None,
        computation_policy: ComputationPolicy | None = None,
    ) -> None:
        super().__init__(
            distribution_type=distribution_type,
            entry_computations=entry_computations,
            support=support,
            sampling_strategy=sampling_strategy,
            computation_strategy=computation_strategy,
            computation_policy=computation_policy,
        )
        self._bases = MappingProxyType(
            {role: LightweightDistribution.from_distribution(base) for role, base in bases.items()}
        )
        if not hasattr(self, "_method_specs"):
            self._method_specs: NormalizedTransformationMethodSpecsMap = MappingProxyType({})
        if not hasattr(self, "_operation_state"):
            self._operation_state: Any = None
        self._transformation_name = transformation_name

    @property
    def bases(self) -> Mapping[ParentRole, Distribution]:
        """Get parent distributions grouped by their logical roles."""
        return self._bases

    @property
    @abstractmethod
    def parent_roles(self) -> tuple[ParentRole, ...]:
        """Get deterministic parent roles used by this transformed distribution."""

    @property
    def transformation_name(self) -> TransformationName:
        """Get the logical name of the transformation."""
        return self._transformation_name

    @staticmethod
    def _resolve_transformation_methods(
        *,
        methods: TransformationMethodSpecsMap | None,
        default_methods: TransformationMethodSpecsMap,
    ) -> TransformationMethodSpecsMap:
        """Resolve transformation methods from user input or defaults."""
        return default_methods if methods is None else methods

    @property
    def method_specs(self) -> NormalizedTransformationMethodSpecsMap:
        """Normalized immutable specifications for this distribution's variants."""
        return self._method_specs

    @property
    def operation_state(self) -> Any:
        """Explicit parameters passed intact to a selected factory."""
        return self._operation_state

    def _build_transformation_entry_computations(
        self,
        *,
        transformation_name: TransformationName,
        bases: Mapping[ParentRole, Distribution],
        methods: TransformationMethodSpecsMap,
        source_validator: Callable[[ParentRole, GenericCharacteristicName], bool] | None = None,
    ) -> Mapping[GenericCharacteristicName, Mapping[LabelName, TransformationMethod[Any, Any]]]:
        from pysatl_core.transformations.transformation_method import normalize_specs

        self._method_specs = normalize_specs(methods, self.operation_state, bases)
        return {
            target: {
                name: TransformationMethod(
                    spec=spec, owner=self, transformation=transformation_name
                )
                for name, spec in variants.items()
            }
            for target, variants in self._method_specs.items()
        }

    def approximate(
        self,
        methods: Mapping[GenericCharacteristicName, CharacteristicApproximationMethod],
        **options: Any,
    ) -> ApproximatedDistribution:
        """
        Approximate selected characteristics of the current derivation.

        Parameters
        ----------
        methods : Mapping[GenericCharacteristicName, CharacteristicApproximationMethod]
            Mapping from characteristic names to characteristic-level
            approximation methods.
        **options : Any
            Extra options forwarded to each approximation method.

        Returns
        -------
        ApproximatedDistribution
            Distribution with materialized approximations for selected
            characteristics.
        """
        if not methods:
            raise ValueError("At least one characteristic approximation method must be provided.")

        entry_computations: dict[GenericCharacteristicName, AnalyticalComputation[Any, Any]] = {}
        for characteristic_name, method in methods.items():
            computation = method.approximate(
                self,
                **options,
            )
            if computation.target != characteristic_name:
                raise ValueError(
                    "Approximation method returned computation for a mismatched "
                    f"target: expected '{characteristic_name}', got '{computation.target}'."
                )
            entry_computations[characteristic_name] = computation

        return ApproximatedDistribution(
            distribution_type=self.distribution_type,
            entry_computations=entry_computations,
            support=self.support,
            sampling_strategy=self.sampling_strategy,
            computation_strategy=self.computation_strategy,
        )

    @abstractmethod
    def _clone_with_strategies(
        self,
        *,
        sampling_strategy: SamplingStrategy | None | object = _KEEP,
        computation_strategy: ComputationStrategy | None | object = _KEEP,
    ) -> DerivedDistribution:
        """
        Return a copy of the derived distribution with updated strategies.

        Concrete subclasses must preserve their own transformation
        parameters while applying strategy overrides.
        """
        _ = sampling_strategy, computation_strategy
        raise NotImplementedError


class ApproximatedDistribution(DerivedDistribution):
    """
    Derived distribution whose entry computations were materialized by an
    external approximator.

    Parameters
    ----------
    distribution_type : DistributionType
        Type descriptor of the approximated distribution.
    entry_computations : Mapping[
        GenericCharacteristicName,
        (
            AnalyticalComputation[Any, Any]
            | Mapping[LabelName, AnalyticalComputation[Any, Any]]
        ),
    ]
        Materialized methods produced by the approximator.
        They are exposed in ``entry_computations`` for strategy
        resolution, but are never treated as fully analytical.
    support : Support | None, optional
        Support of the approximated distribution.
    sampling_strategy : SamplingStrategy | None, optional
        Sampling strategy to expose.
    computation_strategy : ComputationStrategy | None, optional
        Characteristic resolution strategy.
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
        computation_policy: ComputationPolicy | None = None,
    ) -> None:
        super().__init__(
            distribution_type=distribution_type,
            bases={},
            entry_computations=entry_computations,
            transformation_name=TransformationName.APPROXIMATION,
            support=support,
            sampling_strategy=sampling_strategy,
            computation_strategy=computation_strategy,
            computation_policy=computation_policy,
        )

    @property
    def parent_roles(self) -> tuple[ParentRole, ...]:
        """Return empty parent roles for approximation-based derived distributions."""
        return ()

    def _clone_with_strategies(
        self,
        *,
        sampling_strategy: SamplingStrategy | None | object = _KEEP,
        computation_strategy: ComputationStrategy | None | object = _KEEP,
    ) -> ApproximatedDistribution:
        """Return a copy of the approximated distribution with updated strategies."""
        return ApproximatedDistribution(
            distribution_type=self.distribution_type,
            entry_computations=self.entry_computations,
            support=self.support,
            sampling_strategy=self._new_sampling_strategy(sampling_strategy),
            computation_strategy=self._new_computation_strategy(computation_strategy),
            computation_policy=self.computation_policy,
        )


__all__ = [
    "ApproximatedDistribution",
    "DerivedDistribution",
    "LightweightDistribution",
]
