"""
Transformation computation primitives.

This module defines entry computations produced by distribution
transformations. A transformation method remains compatible with AnalyticalComputation
so that transformed distributions continue to participate in the
existing characteristic graph and computation strategy.
"""

from __future__ import annotations

__author__ = "Leonid Elkin"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Mapping
from typing import TYPE_CHECKING

from pysatl_core.distributions.computations.computation import AnalyticalComputation
from pysatl_core.types import (
    GenericCharacteristicName,
    ParentRole,
    ResolvedSourceMethods,
    SourceRequirements,
    TransformationEvaluator,
    TransformationName,
)

if TYPE_CHECKING:
    from pysatl_core.distributions.distribution import Distribution


class TransformationMethod[In, Out](AnalyticalComputation[In, Out]):
    """
    Entry computation originating from a transformation.

    Parameters
    ----------
    target : GenericCharacteristicName
        Name of the target characteristic produced by the transformation.
    transformation : TransformationName
        Logical name of the transformation that created this computation.
    bases : Mapping[ParentRole, Distribution]
        Parent distributions grouped by role.
    source_requirements : SourceRequirements
        Required parent characteristics used to build the computation.
    evaluator : TransformationEvaluator[In, Out]
        Factory producing a transformed computation callable.
    owner : object
        Transformation object passed to ``evaluator``.
    """

    __slots__ = (
        "transformation",
        "source_requirements",
    )

    transformation: TransformationName
    source_requirements: SourceRequirements

    def __init__(
        self,
        *,
        target: GenericCharacteristicName,
        transformation: TransformationName,
        bases: Mapping[ParentRole, Distribution],
        source_requirements: SourceRequirements,
        evaluator: TransformationEvaluator[In, Out],
        owner: object,
    ) -> None:
        """
        Build a transformation method with source-semantics metadata.

        Parameters
        ----------
        target : GenericCharacteristicName
            Target characteristic produced by the method.
        transformation : TransformationName
            Logical transformation name.
        bases : Mapping[ParentRole, Distribution]
            Parent distributions grouped by role.
        source_requirements : SourceRequirements
            Required parent characteristics.
        evaluator : TransformationEvaluator[In, Out]
            Factory producing the bound transformed computation from resolved
            parent methods.
        owner : object
            Transformation object passed to ``evaluator``.

        Raises
        ------
        ValueError
            If none of required source characteristics is present in parent
            entry computations.
        """
        normalized_requirements: SourceRequirements = {
            role: tuple(characteristics) for role, characteristics in source_requirements.items()
        }
        has_any_present_source = False

        for role, characteristics in normalized_requirements.items():
            base = bases[role]
            for characteristic in characteristics:
                has_any_present_source = (
                    has_any_present_source or characteristic in base.entry_computations
                )

        if not has_any_present_source:
            raise ValueError(
                "Transformation method requires at least one present source characteristic."
            )

        resolved: ResolvedSourceMethods = {
            role: {
                characteristic: bases[role].query_method(characteristic)
                for characteristic in characteristics
            }
            for role, characteristics in normalized_requirements.items()
        }
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "func", evaluator(owner, resolved))
        object.__setattr__(self, "transformation", transformation)
        object.__setattr__(self, "source_requirements", normalized_requirements)


__all__ = [
    "TransformationMethod",
]
