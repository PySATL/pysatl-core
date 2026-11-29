"""
Distribution Interface

This module defines the public Distribution protocol that serves as the
abstract interface for all probability distributions in the system.
"""

from __future__ import annotations

__author__ = "Leonid Elkin, Mikhail Mikhailov"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from abc import ABC, abstractmethod
from collections.abc import Mapping
from copy import copy, deepcopy
from types import MappingProxyType
from typing import TYPE_CHECKING, Self, cast

from pysatl_core.distributions.strategies import (
    ComputationPlan,
    ComputationStrategy,
    SamplingStrategy,
)
from pysatl_core.types import DEFAULT_ENTRY_COMPUTATION_LABEL, NumericArray

_KEEP: object = object()


if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from pysatl_core.distributions.computations.computation import AnalyticalComputation
    from pysatl_core.distributions.computations.options import StepOptions
    from pysatl_core.distributions.policies import ComputationPolicy
    from pysatl_core.distributions.support import Support
    from pysatl_core.types import (
        DistributionType,
        GenericCharacteristicName,
        LabelName,
        Method,
    )


class Distribution(ABC):
    """
    Protocol defining the interface for probability distributions.

    This protocol is the central abstraction used throughout the system.
    Concrete distribution implementations must provide the properties and
    methods defined here.

    Attributes
    ----------
    distribution_type : DistributionType
        Type information about the distribution (kind, dimension, etc.).
    entry_computations : Mapping
        Read-only view of distribution-provided starting methods, keyed by
        characteristic and label. Presence does not imply an analytical
        derivation chain.
    sampling_strategy : SamplingStrategy
        Strategy for generating random samples.
    computation_strategy : ComputationStrategy
        Strategy for computing characteristics and conversions.
    support : Support or None
        Support of the distribution, if defined.

    Notes
    -----
    **Array semantics for analytical characteristics**

    Analytical characteristic methods (e.g. ``pdf``, ``cdf``) should be
    implemented to accept and return NumPy arrays directly (array semantics).
    This is the recommended approach because it enables efficient vectorised
    evaluation.

    If a method accepts only scalar inputs, the computation infrastructure
    will wrap it automatically via ``numpy.vectorize``, but this incurs a
    per-element Python call overhead and is significantly slower for large
    inputs.
    """

    def __init__(
        self,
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
        """
        Initialize common distribution state.

        Parameters
        ----------
        distribution_type : DistributionType
            Type information about the distribution (kind, dimension, etc.).
        entry_computations : Mapping
            Distribution-provided characteristic methods.
            These methods need not be analytical.

            .. note::
                Each characteristic callable should accept and return NumPy
                arrays (array semantics).  Scalar-only callables are wrapped
                automatically via ``numpy.vectorize``, but at a significant
                per-element overhead cost.
        support : Support or None, default=None
            Support of the distribution.
        sampling_strategy : SamplingStrategy or None, default=None
            Sampling strategy instance. If omitted, univariate default is used.
        computation_strategy : ComputationStrategy or None, default=None
            Computation strategy instance. If omitted, default strategy is used.
        """
        from pysatl_core.distributions.strategies import DefaultComputationStrategy
        from pysatl_core.sampling.default import DefaultSamplingUnivariateStrategy

        self._computation_identity = object()
        self._computation_policy = computation_policy
        self._distribution_type = distribution_type
        normalized_entries: dict[
            GenericCharacteristicName, dict[LabelName, AnalyticalComputation[Any, Any]]
        ] = {}
        for characteristic_name, methods in entry_computations.items():
            if isinstance(methods, Mapping):
                normalized_entries[characteristic_name] = dict(methods)
            else:
                normalized_entries[characteristic_name] = {DEFAULT_ENTRY_COMPUTATION_LABEL: methods}

        if not normalized_entries:
            raise ValueError("Distribution requires at least one entry computation.")

        for characteristic_name, labeled_methods in normalized_entries.items():
            if not labeled_methods:
                raise ValueError(
                    f"Characteristic '{characteristic_name}' must provide at least one "
                    "entry computation."
                )

        self._entry_computations = MappingProxyType(
            {
                characteristic_name: MappingProxyType(labeled_methods)
                for characteristic_name, labeled_methods in normalized_entries.items()
            }
        )
        self._support = support
        self._sampling_strategy = sampling_strategy or DefaultSamplingUnivariateStrategy()
        self._computation_strategy = computation_strategy or DefaultComputationStrategy()

    @property
    def distribution_type(self) -> DistributionType:
        """Return type metadata of the distribution (kind, dimension, etc.)."""
        return self._distribution_type

    @property
    def entry_computations(
        self,
    ) -> Mapping[GenericCharacteristicName, Mapping[LabelName, AnalyticalComputation[Any, Any]]]:
        """
        Return the read-only mapping of distribution-provided entry methods.

        Both mapping levels are immutable views. The methods themselves are
        created when the distribution is constructed.
        """
        return self._entry_computations

    @property
    def bases(self) -> Mapping[str, Distribution]:
        return MappingProxyType({})

    @property
    def operation_state(self) -> Any:
        return None

    @property
    def computation_policy(self) -> ComputationPolicy:
        from pysatl_core.distributions.policies import DEFAULT_COMPUTATION_POLICY

        return self._computation_policy or DEFAULT_COMPUTATION_POLICY

    def with_computation_policy(self, policy: ComputationPolicy | None) -> Self:
        """Copy preferences while retaining the same immutable parent snapshots."""
        from pysatl_core.transformations.transformation_method import TransformationMethod

        cloned = copy(self)
        cloned._computation_identity = object()
        cloned._computation_policy = policy
        cloned._entry_computations = MappingProxyType(
            {
                target: MappingProxyType(
                    {
                        name: TransformationMethod(
                            spec=method.spec, owner=cloned, transformation=method.transformation
                        )
                        if isinstance(method, TransformationMethod)
                        else method
                        for name, method in variants.items()
                    }
                )
                for target, variants in self.entry_computations.items()
            }
        )
        return cloned

    @property
    def sampling_strategy(self) -> SamplingStrategy:
        """Return the currently attached sampling strategy."""
        return self._sampling_strategy

    @property
    def computation_strategy(self) -> ComputationStrategy:
        """Return the currently attached computation strategy."""
        return self._computation_strategy

    @property
    def support(self) -> Support | None:
        """Return the support of the distribution, if it is defined."""
        return self._support

    @abstractmethod
    def _clone_with_strategies(
        self,
        *,
        sampling_strategy: SamplingStrategy | None | object = _KEEP,
        computation_strategy: ComputationStrategy | None | object = _KEEP,
    ) -> Distribution:
        """
        Return a cloned distribution with updated strategies.

        The ``_KEEP`` sentinel means the existing strategy should be preserved
        for that side.
        """
        ...

    def _new_sampling_strategy(
        self,
        sampling_strategy: SamplingStrategy | None | object = _KEEP,
    ) -> SamplingStrategy | None:
        """
        Resolve sampling strategy for cloning.

        When ``sampling_strategy`` is ``_KEEP``, returns a deep copy of the
        current sampling strategy.
        """
        return cast(
            SamplingStrategy | None,
            deepcopy(self._sampling_strategy) if sampling_strategy is _KEEP else sampling_strategy,
        )

    def _new_computation_strategy(
        self,
        computation_strategy: ComputationStrategy | None | object = _KEEP,
    ) -> ComputationStrategy | None:
        """
        Resolve computation strategy for cloning.

        When ``computation_strategy`` is ``_KEEP``, returns a deep copy of the
        current computation strategy.
        """
        return cast(
            ComputationStrategy | None,
            deepcopy(self._computation_strategy)
            if computation_strategy is _KEEP
            else computation_strategy,
        )

    def with_sampling_strategy(self, sampling_strategy: SamplingStrategy | None) -> Self:
        """Return a copy of this distribution with an updated sampling strategy."""
        return cast(
            Self, self._clone_with_strategies(sampling_strategy=sampling_strategy)
        ).with_computation_policy(self.computation_policy)

    def with_computation_strategy(self, computation_strategy: ComputationStrategy | None) -> Self:
        """Return a copy of this distribution with an updated computation strategy."""
        return cast(
            Self,
            self._clone_with_strategies(computation_strategy=computation_strategy),
        ).with_computation_policy(self.computation_policy)

    def with_strategies(
        self,
        *,
        sampling_strategy: SamplingStrategy | None | object = _KEEP,
        computation_strategy: ComputationStrategy | None | object = _KEEP,
    ) -> Self:
        """Return a copy of this distribution with updated strategies."""
        return cast(
            Self,
            self._clone_with_strategies(
                sampling_strategy=sampling_strategy,
                computation_strategy=computation_strategy,
            ),
        ).with_computation_policy(self.computation_policy)

    def query_method(
        self,
        characteristic_name: GenericCharacteristicName,
        options: StepOptions | None = None,
        *,
        characteristic_options: Mapping[str, Any] | None = None,
        computation_defaults: Mapping[str, Any] | None = None,
        domain: tuple[float, float] | None = None,
        variant_name: LabelName | None = None,
    ) -> Method[Any, Any]:
        """
        Query a computation method for a specific characteristic.

        Parameters
        ----------
        characteristic_name : str
            Name of the characteristic to compute (e.g., "pdf", "cdf").
        options : StepOptions | None, default=None
            Per-step options built via
            :meth:`ComputationPlan.with_options`.  When ``None``, every
            edge uses its declared defaults.
        characteristic_options : Mapping[str, Any] | None, default=None
            Shared characteristic options broadcast to every step that
            declares a matching :class:`CharacteristicOption`.  These are
            intrinsic to the characteristic (e.g. ``eps``, ``x0`` for PPF)
            and affect the *meaning* of the result and the cache key.
        computation_defaults : Mapping[str, Any] | None, default=None
            Per-call computation option defaults.  Override the strategy-level
            defaults and hardcoded descriptor defaults, but are overridden by
            per-step values in ``options``.  Both option kinds affect the preparation cache key.

        Returns
        -------
        Method
            Callable method that computes the characteristic.
        """
        return self.computation_strategy.query_method(
            characteristic_name,
            self,
            options,
            characteristic_options=characteristic_options,
            computation_defaults=computation_defaults,
            domain=domain,
            variant_name=variant_name,
        )

    def explain_computation_path(
        self,
        characteristic_name: GenericCharacteristicName,
        options: StepOptions | None = None,
        *,
        characteristic_options: Mapping[str, Any] | None = None,
        computation_defaults: Mapping[str, Any] | None = None,
        domain: tuple[float, float] | None = None,
        variant_name: LabelName | None = None,
    ) -> ComputationPlan:
        """
        Describe how the attached computation strategy will compute a characteristic.

        Returns an :class:`ComputationPlan` listing every step (loop or
        conversion edge) and the option descriptors that will be consulted
        at each step.  The plan is also pinned by the strategy, so a
        subsequent :meth:`query_method` / :meth:`calculate_characteristic`
        call for the same ``characteristic_name`` follows exactly the
        same edges -- which is useful for introspection and protects
        against non-deterministic strategy choices.

        Parameters
        ----------
        characteristic_name : str
            Name of the characteristic to introspect.

        Returns
        -------
        ComputationPlan
            The plan describing the resolution path.
        """
        return self.computation_strategy.explain_computation_path(
            characteristic_name,
            self,
            options,
            characteristic_options=characteristic_options,
            computation_defaults=computation_defaults,
            domain=domain,
            variant_name=variant_name,
        )

    def calculate_characteristic(
        self,
        characteristic_name: GenericCharacteristicName,
        value: Any,
        options: StepOptions | None = None,
        *,
        characteristic_options: Mapping[str, Any] | None = None,
        computation_defaults: Mapping[str, Any] | None = None,
        domain: tuple[float, float] | None = None,
        variant_name: LabelName | None = None,
    ) -> Any:
        """
        Calculate a characteristic at the given value.

        Parameters
        ----------
        characteristic_name : str
            Name of the characteristic to compute.
        value : Any
            Point(s) at which to evaluate the characteristic.
        options : StepOptions | None, default=None
            Per-step options built via
            :meth:`ComputationPlan.with_options`.
        characteristic_options : Mapping[str, Any] | None, default=None
            Shared characteristic options broadcast to every step that
            declares a matching :class:`CharacteristicOption`.
        computation_defaults : Mapping[str, Any] | None, default=None
            Per-call computation option defaults.

        Returns
        -------
        Any
            Value of the characteristic at the given point(s).
        """
        return self.query_method(
            characteristic_name,
            options,
            characteristic_options=characteristic_options,
            computation_defaults=computation_defaults,
            domain=domain,
            variant_name=variant_name,
        )(value)

    def sample(self, n: int, **options: Any) -> NumericArray:
        """
        Generate random samples from the distribution.

        Parameters
        ----------
        n : int
            Number of samples to generate.
        **options : Any
            Additional sampling options forwarded to the underlying
            sampling strategy.

        Returns
        -------
        NumericArray
            NumPy array containing ``n`` generated samples.
            The exact array shape depends on the distribution and
            the sampling strategy.
        """
        return self.sampling_strategy.sample(n, distr=self, **options)
