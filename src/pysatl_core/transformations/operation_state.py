"""Explicit, detached parameters consumed by built-in transformation factories."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import inf
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from pysatl_core.distributions.computations.computation import Method
from pysatl_core.distributions.distribution import Distribution
from pysatl_core.distributions.support import (
    ContinuousSupport,
    ExplicitTableDiscreteSupport,
    Support,
)
from pysatl_core.transformations.operations.methods._utils import (
    _CachedDiscreteMassTable,
    _eval_method_scalar,
)
from pysatl_core.types import (
    BinaryOperationName,
    CharacteristicName,
    DistributionType,
    NumericArray,
    ParentRole,
    ResolvedSourceMethods,
)


@dataclass(frozen=True)
class OperationState:
    """Factory parameters and numerical helpers, with snapshots as the only parents.

    The strategy passes this object intact. Custom factories may instead use
    any explicitly supplied operation-state object of their own.
    """

    distribution_type: DistributionType
    bases: Mapping[ParentRole, Distribution]
    support: Support | None = None
    scale: float = 1.0
    shift: float = 0.0
    operation: BinaryOperationName | None = None
    weights: tuple[float, ...] = ()
    _cached_discrete_mass_table: _CachedDiscreteMassTable | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "bases", MappingProxyType(dict(self.bases)))

    @property
    def parent_roles(self) -> tuple[ParentRole, ...]:
        return tuple(self.bases)

    @property
    def left_distribution(self) -> Distribution:
        return self.bases["left"]

    @property
    def right_distribution(self) -> Distribution:
        return self.bases["right"]

    @property
    def components(self) -> tuple[Distribution, ...]:
        return tuple(self.bases.values())

    @property
    def _precomputed_support(self) -> Support | None:
        return self.support

    @property
    def _roles(self) -> tuple[ParentRole, ...]:
        return self.parent_roles

    @property
    def _weights(self) -> tuple[float, ...]:
        return self.weights

    @property
    def _discrete_points(self) -> NumericArray | None:
        if isinstance(self.support, ExplicitTableDiscreteSupport):
            return np.asarray(self.support.points, dtype=float)
        return None

    def _continuous_bounds_for_role(self, role: ParentRole) -> tuple[float, float]:
        support = self.bases[role].support
        if isinstance(support, ContinuousSupport):
            return float(support.left), float(support.right)
        return -inf, inf

    def _discrete_points_for_role(self, role: ParentRole) -> NumericArray:
        support = self.bases[role].support
        if not isinstance(support, ExplicitTableDiscreteSupport):
            raise RuntimeError("Discrete computations require ExplicitTableDiscreteSupport.")
        return np.asarray(support.points, dtype=float)

    def _operation_value_array(self, left: NumericArray, right: NumericArray) -> NumericArray:
        if self.operation == BinaryOperationName.ADD:
            return left + right
        if self.operation == BinaryOperationName.SUB:
            return left - right
        if self.operation == BinaryOperationName.MUL:
            return left * right
        if self.operation == BinaryOperationName.DIV:
            return cast(NumericArray, left / right)
        raise ValueError("Unknown binary operation.")

    def _discrete_mass_table(
        self, sources: ResolvedSourceMethods, **options: Any
    ) -> tuple[NumericArray, NumericArray, NumericArray]:
        if self.operation is not None:
            return self._binary_mass_table(sources, **options)
        return self._mixture_mass_table(sources, **options)

    def _binary_mass_table(
        self,
        sources: ResolvedSourceMethods,
        **options: Any,
    ) -> tuple[NumericArray, NumericArray, NumericArray]:
        """Build transformed finite PMF table for discrete parent supports."""
        pmf_methods = {role: sources[role][CharacteristicName.PMF] for role in self.parent_roles}
        cached = self._cached_discrete_mass_table
        if not options and cached is not None and cached.matches(pmf_methods):
            return cached.table

        left_pmf = pmf_methods["left"]
        right_pmf = pmf_methods["right"]
        left_points = self._discrete_points_for_role("left")
        right_points = self._discrete_points_for_role("right")
        left_masses = np.asarray(
            [_eval_method_scalar(left_pmf, float(x), **options) for x in left_points],
            dtype=float,
        )
        right_masses = np.asarray(
            [_eval_method_scalar(right_pmf, float(y), **options) for y in right_points],
            dtype=float,
        )

        positive_left = np.nonzero(left_masses > 0.0)[0]
        positive_right = np.nonzero(right_masses > 0.0)[0]
        left_values = left_points[positive_left]
        left_weights = left_masses[positive_left]
        right_values = right_points[positive_right]
        right_weights = right_masses[positive_right]

        if self.operation == BinaryOperationName.DIV:
            nonzero_mask = ~np.isclose(right_values, 0.0, atol=0.0, rtol=0.0)
            right_values = right_values[nonzero_mask]
            right_weights = right_weights[nonzero_mask]

        if left_values.size == 0 or right_values.size == 0:
            raise RuntimeError("Binary discrete transformation produced an empty PMF table.")

        transformed = self._operation_value_array(
            left_values[:, None], right_values[None, :]
        ).reshape(-1)
        pair_weights = (left_weights[:, None] * right_weights[None, :]).reshape(-1)

        rounded_points = np.round(transformed, 12)
        unique_points, inverse = np.unique(rounded_points, return_inverse=True)
        accumulated_masses = np.zeros_like(unique_points, dtype=float)
        np.add.at(accumulated_masses, inverse, pair_weights)

        positive_mass_mask = accumulated_masses > 0.0
        points = unique_points[positive_mass_mask]
        masses = accumulated_masses[positive_mass_mask]
        total = float(np.sum(masses))
        if total <= 0.0:
            raise RuntimeError("Binary discrete transformation produced non-positive total mass.")
        masses = cast(NumericArray, masses / total)
        cdf_values = cast(NumericArray, np.cumsum(masses, dtype=float))
        cdf_values[-1] = 1.0
        output = (points, masses, cdf_values)
        if not options:
            object.__setattr__(
                self,
                "_cached_discrete_mass_table",
                _CachedDiscreteMassTable(methods=pmf_methods, table=output),
            )
        return output

    def _mixture_mass_table(
        self,
        sources: ResolvedSourceMethods,
        **options: Any,
    ) -> tuple[NumericArray, NumericArray, NumericArray]:
        """Build normalized finite PMF table for discrete mixture."""
        pmf_methods = {role: sources[role][CharacteristicName.PMF] for role in self.parent_roles}
        cached = self._cached_discrete_mass_table
        if not options and cached is not None and cached.matches(pmf_methods):
            return cached.table

        if self._discrete_points is None:
            raise RuntimeError(
                "Discrete finite mixture requires ExplicitTableDiscreteSupport for every component."
            )

        methods = [
            cast(Method[NumericArray, NumericArray], pmf_methods[role]) for role in self._roles
        ]
        points = self._discrete_points
        masses = np.zeros(points.shape, dtype=float)
        for weight, method in zip(self._weights, methods, strict=True):
            masses += float(weight) * np.asarray(method(points, **options), dtype=float)

        masses = np.clip(masses, 0.0, None)
        total = float(np.sum(masses))
        if total <= 0.0:
            raise RuntimeError("Discrete finite mixture produced non-positive total mass.")

        masses = cast(NumericArray, masses / total)
        cdf_values = cast(NumericArray, np.cumsum(masses, dtype=float))
        cdf_values[-1] = 1.0
        output = (points, masses, cdf_values)
        if not options:
            object.__setattr__(
                self,
                "_cached_discrete_mass_table",
                _CachedDiscreteMassTable(methods=pmf_methods, table=output),
            )
        return output
