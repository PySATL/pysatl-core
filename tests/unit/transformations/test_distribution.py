from __future__ import annotations

__author__ = "Leonid Elkin"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from typing import Any, cast

import pytest

from pysatl_core.distributions.computations.computation import AnalyticalComputation
from pysatl_core.distributions.registry import characteristic_registry
from pysatl_core.transformations.distribution import ApproximatedDistribution, DerivedDistribution
from pysatl_core.types import (
    DEFAULT_ENTRY_COMPUTATION_LABEL,
    CharacteristicName,
    ComputationFunc,
    Kind,
    TransformationName,
)
from tests.unit.distributions.test_basic import DistributionTestBase


class TestDerivedDistribution(DistributionTestBase):
    def test_derived_distribution_is_abstract(self) -> None:
        base = self.make_logistic_cdf_distribution()
        derived_distribution_cls: Any = DerivedDistribution

        with pytest.raises(TypeError, match="abstract"):
            _ = derived_distribution_cls(
                distribution_type=base.distribution_type,
                bases={},
                entry_computations=base.entry_computations,
                transformation_name=TransformationName.AFFINE,
            )


class TestApproximatedDistribution(DistributionTestBase):
    def test_materialized_methods_use_entry_loops(self) -> None:
        def _cdf(data: float, **_options: Any) -> float:
            return data

        source = self.make_logistic_cdf_distribution()
        approx = ApproximatedDistribution(
            distribution_type=source.distribution_type,
            entry_computations={
                CharacteristicName.CDF: {
                    label: AnalyticalComputation[float, float](
                        target=CharacteristicName.CDF,
                        func=cast(ComputationFunc[float, float], _cdf),
                    )
                    for label in (DEFAULT_ENTRY_COMPUTATION_LABEL, "alternate")
                }
            },
            support=source.support,
        )

        assert getattr(approx.distribution_type, "kind", None) == Kind.CONTINUOUS
        assert approx.parent_roles == ()
        assert (
            approx.explain_computation_path(CharacteristicName.CDF).steps[0].edge_kind
            == "entry_loop"
        )
        assert (
            approx.explain_computation_path(CharacteristicName.CDF).steps[0].edge_kind
            == "entry_loop"
        )

        view = characteristic_registry().view(approx)
        for cdf_loop in view.variants(CharacteristicName.CDF, CharacteristicName.CDF).values():
            assert cdf_loop.edge_kind() == "entry_loop"
            assert cdf_loop.edge_kind() == "entry_loop"
