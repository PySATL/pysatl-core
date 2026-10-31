"""
Core Type Definitions

Fundamental types and data structures used throughout the PySATL core.
"""

from __future__ import annotations

__author__ = "Leonid Elkin, Mikhail Mikhailov"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum, StrEnum, auto
from math import inf, isnan
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np
from mypy_extensions import KwArg
from numpy.typing import NDArray

if TYPE_CHECKING:
    from pysatl_core.distributions.computations.computation import (
        AnalyticalComputation,
        EvaluatorMethod,
        FittedComputationMethod,
        FitterMethod,
    )


class Kind(StrEnum):
    """
    Enumeration of distribution kinds.

    Attributes
    ----------
    DISCRETE : str
        Discrete probability distribution.
    CONTINUOUS : str
        Continuous probability distribution.
    """

    DISCRETE = "discrete"
    CONTINUOUS = "continuous"


class DistributionType:
    """
    Base class for distribution type descriptors.

    Provides a feature interface used by the characteristic registry
    to query distribution properties.
    """

    __slots__ = ()

    @property
    def registry_features(self) -> Mapping[str, Any]:
        """
        Get features used by the characteristic registry.

        Returns
        -------
        Mapping[str, Any]
            Dictionary of feature names to values.

        Notes
        -----
        Default implementation exposes public dataclass fields and
        simple attributes. Subclasses may override to provide derived
        or computed features.
        """
        data: dict[str, Any] = {}

        fields = getattr(self, "__dataclass_fields__", None)
        if fields is not None:
            for name in fields:
                data[name] = getattr(self, name)

        return data


@dataclass(frozen=True, slots=True)
class EuclideanDistributionType(DistributionType):
    """
    Distribution type for Euclidean space distributions.

    Parameters
    ----------
    kind : Kind
        Distribution kind (discrete or continuous).
    dimension : int
        Spatial dimension (e.g., 1 for univariate).
    """

    kind: Kind
    dimension: int


UnivariateContinuous = EuclideanDistributionType(kind=Kind.CONTINUOUS, dimension=1)
"""Predefined DistributionType object for univariate continuous distributions."""

UnivariateDiscrete = EuclideanDistributionType(kind=Kind.DISCRETE, dimension=1)
"""Predefined DistributionType object for univariate discrete distributions."""

type NumPyNumber = np.floating[Any] | np.integer[Any]
"""Type alias for NumPy numeric types."""

type Number = NumPyNumber | int | float
"""Type alias for all numeric types."""

type NumericArray = NDArray[NumPyNumber]
"""Type alias for numeric arrays."""

type ComplexArray = NDArray[np.complexfloating[Any]]
"""Type alias for complex arrays."""

type BoolArray = NDArray[np.bool_]
"""Type alias for boolean arrays."""


class ContinuousSupportShape1D(Enum):
    """
    Enumeration of 1D continuous support shapes.

    Attributes
    ----------
    REAL_LINE
        Entire real line (-∞, ∞).
    RAY_LEFT
        Left-bounded ray [a, ∞) or (a, ∞).
    RAY_RIGHT
        Right-bounded ray (-∞, b] or (-∞, b).
    BOUNDED_INTERVAL
        Bounded interval [a, b], (a, b], [a, b), or (a, b).
    EMPTY
        Empty support.
    SINGLE_POINT
        Single point {a}.
    """

    REAL_LINE = auto()
    RAY_LEFT = auto()
    RAY_RIGHT = auto()
    BOUNDED_INTERVAL = auto()
    EMPTY = auto()
    SINGLE_POINT = auto()


@dataclass(frozen=True, slots=True)
class Interval1D:
    """
    1D interval with configurable closure.

    Parameters
    ----------
    left : float, default=-inf
        Left endpoint of the interval.
    right : float, default=inf
        Right endpoint of the interval.
    left_closed : bool, default=True
        Whether left endpoint is included (ignored if left = -inf).
    right_closed : bool, default=True
        Whether right endpoint is included (ignored if right = inf).
    """

    left: float = -inf
    right: float = inf
    left_closed: bool = True
    right_closed: bool = True

    def __post_init__(self) -> None:
        """Adjust closure for infinite endpoints."""
        if self.left == -inf and self.left_closed:
            object.__setattr__(self, "left_closed", False)
        if self.right == inf and self.right_closed:
            object.__setattr__(self, "right_closed", False)

    @overload
    def contains(self, x: Number) -> bool: ...

    @overload
    def contains(self, x: NumericArray) -> BoolArray: ...

    def contains(self, x: Number | NumericArray) -> bool | BoolArray:
        """
        Check if point(s) are contained in the interval.

        Parameters
        ----------
        x : Number or NumericArray
            Point(s) to check.

        Returns
        -------
        bool or BoolArray
            True for points within the interval, False otherwise.
        """
        arr = np.asarray(x)

        left_ok = (arr > self.left) | (self.left_closed & (arr >= self.left))
        right_ok = (arr < self.right) | (self.right_closed & (arr <= self.right))
        result = left_ok & right_ok

        if np.ndim(arr) == 0:
            return bool(result)

        return result

    def __contains__(self, x: object) -> bool:
        """Check if a single point is in the interval."""
        return bool(self.contains(cast(Number, x)))

    @property
    def is_empty(self) -> bool:
        """Check if the interval is empty."""
        if self.left > self.right:
            return True

        return bool(self.left == self.right and not (self.left_closed and self.right_closed))

    @property
    def shape(self) -> ContinuousSupportShape1D:
        """
        Get the topological shape of the interval.

        Returns
        -------
        ContinuousSupportShape1D
            Classification of the interval's shape.
        """
        if self.is_empty:
            return ContinuousSupportShape1D.EMPTY

        if self.left == self.right and self.left_closed and self.right_closed:
            return ContinuousSupportShape1D.SINGLE_POINT

        if self.left == -inf and self.right == inf:
            return ContinuousSupportShape1D.REAL_LINE
        if self.left == -inf and self.right < inf:
            return ContinuousSupportShape1D.RAY_LEFT
        if self.left > -inf and self.right == inf:
            return ContinuousSupportShape1D.RAY_RIGHT
        return ContinuousSupportShape1D.BOUNDED_INTERVAL


if TYPE_CHECKING:
    type Method[In, Out] = AnalyticalComputation[In, Out] | FittedComputationMethod[In, Out]
else:
    type Method[In, Out] = Any
"""Type alias for a distribution computation method (analytical or fitted)."""

type GenericCharacteristicName = str
"""Type alias for characteristic names (e.g., 'pdf', 'cdf')."""

type LabelName = str
"""Type alias for labels that distinguish computation variants."""

DEFAULT_ENTRY_COMPUTATION_LABEL: LabelName = "PySATL_default_analytical_computation"
"""Default label for entry methods when a label is not explicitly provided."""
DEFAULT_ANALYTICAL_COMPUTATION_LABEL: LabelName = DEFAULT_ENTRY_COMPUTATION_LABEL
"""Compatibility alias retaining the original default label value."""

type ParametrizationName = str
"""Type alias for parametrization names."""


type ComputationFunc[In, Out] = Callable[[KwArg(Any)], Out] | Callable[[In, KwArg(Any)], Out]
"""Callable for a characteristic computation.

Used for functions that are called either without positional arguments
(nullary characteristics like mean/var) or with exactly one positional
argument (pointwise characteristics like pdf/cdf/ppf).

Keyword-only options (e.g. ``excess=...``) are intentionally not modeled here:
implementations may or may not accept them, and wrappers typically forward
``**options`` dynamically.
"""
type ParentRole = str
"""Type alias for logical roles of parent distributions in a transformation."""

if TYPE_CHECKING:
    type FitterFunc = Callable[..., FittedComputationMethod[NumericArray, NumericArray]]
else:
    type FitterFunc = Callable[..., Any]
"""Callable that fits a computation method to a distribution.

A fitter performs expensive precomputation (e.g. numerical integration,
table construction) and returns a ``FittedComputationMethod`` that can
be cached and reused.

The first positional argument is always a ``Distribution``; additional
keyword arguments are fitter-specific options with explicit defaults.
"""

type EvaluatorFunc = Callable[..., NumericArray]
"""Callable that directly evaluates a characteristic for a distribution.

An evaluator is lightweight and called on every query without caching.
The first positional argument is always a ``Distribution``; it may
optionally accept a second positional data argument.
"""


class CharacteristicName(StrEnum):
    """
    Enumeration of statistical distribution characteristics.

    This enumeration defines standard names for distribution functions,
    moments, and other statistical characteristics used throughout the
    PySATL-core library.

    Note
    ----------
    It also means that these characteristics are accessible via registry graph.
    It doesn't mean that user can't add their characteristics to the graph.
    """

    PDF = "pdf"
    DPDF = "dpdf"
    CDF = "cdf"
    PPF = "ppf"
    PMF = "pmf"
    LPDF = "lpdf"  # unimplemented in graph yet
    CF = "cf"  # unimplemented in graph yet
    SF = "sf"  # unimplemented in graph yet
    MEAN = "mean"  # unimplemented in graph yet
    VAR = "var"  # unimplemented in graph yet
    SKEW = "skewness"  # unimplemented in graph yet
    KURT = "kurtosis"  # unimplemented in graph yet
    MOMENT = "moment"  # unimplemented in graph yet
    CENTRAL_MOMENT = "central_moment"  # unimplemented in graph yet
    STANDARD_MOMENT = "standardized_moment"  # unimplemented in graph yet


class TransformationName(StrEnum):
    """
    Enumeration of built-in distribution transformations.

    Attributes
    ----------
    AFFINE
        Affine transformation ``aX + b``.
    BINARY
        Binary operation on two parent distributions.
    FUNCTION
        Functional transformation ``f(X)``.
    FINITE_MIXTURE
        Finite weighted mixture of component distributions.
    APPROXIMATION
        Materialized approximation of a transformed distribution.
    """

    AFFINE = "affine"
    BINARY = "binary"
    FUNCTION = "function"
    FINITE_MIXTURE = "finite_mixture"
    APPROXIMATION = "approximation"
    ARRAY = "array"


class BinaryOperationName(StrEnum):
    """
    Enumeration of supported binary operations for transformed distributions.

    Attributes
    ----------
    ADD
        Sum ``X + Y``.
    SUB
        Difference ``X - Y``.
    MUL
        Product ``X * Y``.
    DIV
        Ratio ``X / Y``.
    """

    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIV = "div"


class PerformanceWarning(UserWarning):
    """
    Warning emitted when a performance-degrading pattern is detected.

    This warning is raised when a scalar function is used where an
    array-semantic function is expected.  Scalar functions are wrapped
    with ``numpy.vectorize``, which incurs a per-element Python call
    overhead and is significantly slower for large inputs.

    To suppress this warning for a specific call::

        import warnings
        from pysatl_core import PerformanceWarning

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PerformanceWarning)
            result = distribution.calculate_characteristic("pdf", x)

    To fix the root cause, implement the characteristic function to
    accept and return NumPy arrays directly instead of operating on
    scalar values.
    """


class FamilyName(StrEnum):
    NORMAL = "Normal"
    CONTINUOUS_UNIFORM = "ContinuousUniform"
    EXPONENTIAL = "Exponential"
    GAMMA = "Gamma"


# ============================================================================
# Transformations Module Specific Type Aliases
# ============================================================================

type SourceRequirements = Mapping[ParentRole, tuple[GenericCharacteristicName, ...]]
"""Required parent characteristics grouped by logical parent role."""

type ResolvedSourceMethods = dict[
    ParentRole,
    dict[GenericCharacteristicName, Method[Any, Any]],
]
"""Resolved parent methods grouped by logical parent role and characteristic."""

type TransformationEvaluator[In, Out] = Callable[..., ComputationFunc[In, Out]]
"""Factory producing a bound computation function from resolved parent methods."""

type SourceRequirementsResolver = SourceRequirements | Callable[[object], SourceRequirements]
"""Static or owner-bound source requirements resolver."""


@dataclass(frozen=True, slots=True)
class TransformationMethodSpec[In, Out]:
    """Deferred entry variant. Factories receive operation state and resolved parents.

    ``dependency_domains(state, domain, role, characteristic)`` returns the
    required parent argument domain. ``None`` requests full coverage. The
    optional ``dependency_options`` callback returns request keyword arguments
    for that dependency; policy then forwards these to its own strategy.
    """

    source_requirements: SourceRequirementsResolver
    factory: Callable[..., ComputationFunc[In, Out] | FitterMethod | EvaluatorMethod]
    target: GenericCharacteristicName | None = None
    variant_name: LabelName | None = None
    mode: Literal["evaluate", "fit"] = "evaluate"
    dependency_domains: Callable[..., tuple[float, float] | None] | None = None
    dependency_options: Callable[..., Mapping[str, Any]] | None = None
    options_descriptor: Any = None
    coverage: tuple[float, float] | None = None
    requires_finite_domain: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {"fit", "evaluate"}:
            raise ValueError("Execution mode must be 'fit' or 'evaluate'.")
        if not callable(self.source_requirements):
            object.__setattr__(
                self,
                "source_requirements",
                MappingProxyType(
                    {role: tuple(chars) for role, chars in self.source_requirements.items()}
                ),
            )
        if self.coverage is not None:
            left, right = map(float, self.coverage)
            if isnan(left) or isnan(right) or left > right:
                raise ValueError("Variant coverage must be ordered and cannot contain NaN.")
            object.__setattr__(self, "coverage", (left, right))

    def __deepcopy__(self, memo: dict[int, Any]) -> TransformationMethodSpec[In, Out]:
        return self


type TransformationMethodSpecInput = (
    TransformationMethodSpec[Any, Any]
    | tuple[SourceRequirementsResolver, TransformationEvaluator[Any, Any]]
)
"""The existing requirements/factory pair remains an evaluate shorthand."""

type NormalizedTransformationMethodSpecsMap = Mapping[
    GenericCharacteristicName, Mapping[LabelName, TransformationMethodSpec[Any, Any]]
]


type TransformationMethodSpecsMap = Mapping[
    GenericCharacteristicName,
    Mapping[LabelName, TransformationMethodSpecInput],
]
"""Mapping of target characteristic and variant name to deferred specifications."""


type ContinuousCdfEvaluator = Callable[..., ComputationFunc[NumericArray, NumericArray]]
"""Evaluator that builds a continuous CDF computation for binary transformations."""


__all__ = [
    "Kind",
    "EuclideanDistributionType",
    "UnivariateContinuous",
    "UnivariateDiscrete",
    "GenericCharacteristicName",
    "LabelName",
    "DEFAULT_ANALYTICAL_COMPUTATION_LABEL",
    "DEFAULT_ENTRY_COMPUTATION_LABEL",
    "ParametrizationName",
    "ComputationFunc",
    "FitterFunc",
    "EvaluatorFunc",
    "ContinuousCdfEvaluator",
    "TransformationName",
    "BinaryOperationName",
    "ParentRole",
    "ResolvedSourceMethods",
    "SourceRequirements",
    "SourceRequirementsResolver",
    "TransformationEvaluator",
    "TransformationMethodSpec",
    "TransformationMethodSpecInput",
    "TransformationMethodSpecsMap",
    "NormalizedTransformationMethodSpecsMap",
    "DistributionType",
    "Interval1D",
    "ContinuousSupportShape1D",
    "BoolArray",
    "NumPyNumber",
    "Number",
    "NumericArray",
    "CharacteristicName",
    "FamilyName",
    "Method",
    "PerformanceWarning",
]
