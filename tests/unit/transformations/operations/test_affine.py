from __future__ import annotations

__author__ = "Leonid Elkin"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from typing import Any, cast

import numpy as np
import pytest

from pysatl_core.distributions.computations.computation import (
    AnalyticalComputation,
    FittedComputationMethod,
    FitterMethod,
)
from pysatl_core.distributions.registry import characteristic_registry
from pysatl_core.distributions.strategies import DefaultComputationStrategy
from pysatl_core.distributions.support import ContinuousSupport, ExplicitTableDiscreteSupport
from pysatl_core.transformations.lightweight_distribution import LightweightDistribution
from pysatl_core.transformations.operations.distributions.affine import AffineDistribution, affine
from pysatl_core.types import (
    DEFAULT_ENTRY_COMPUTATION_LABEL,
    CharacteristicName,
    ComputationFunc,
    Kind,
    Method,
    ResolvedSourceMethods,
    TransformationMethodSpec,
    TransformationMethodSpecsMap,
    UnivariateDiscrete,
)
from tests.unit.distributions.test_basic import DistributionTestBase
from tests.utils.mocks import MockSamplingStrategy, StandaloneEuclideanUnivariateDistribution


@pytest.mark.parametrize("domain", [(0.2, 0.8), (0.1, 0.9)])
def test_negative_discrete_ppf_prepares_domain_used_at_boundaries(
    domain: tuple[float, float],
) -> None:
    domains: list[tuple[float, float]] = []

    def ppf(data: Any, /, **options: Any) -> Any:
        return np.where(np.asarray(data) <= 0.3, 0.0, 1.0)

    def factory(state: Any, sources: Any) -> FitterMethod:
        def fit(distribution: Any, *, domain: tuple[float, float]) -> Any:
            domains.append(domain)
            return FittedComputationMethod("ppf", (), ppf)

        return FitterMethod("ppf", (), fit)

    base = LightweightDistribution(
        distribution_type=UnivariateDiscrete,
        entry_computations={"ppf": AnalyticalComputation("ppf", ppf)},
        support=ExplicitTableDiscreteSupport([0.0, 1.0]),
    )
    parent = AffineDistribution(
        base,
        scale=1,
        methods={
            "ppf": {
                "fit": TransformationMethodSpec(
                    {}, factory, mode="fit", requires_finite_domain=True
                )
            }
        },
    )
    distribution = affine(parent, scale=-1)
    plan = distribution.explain_computation_path("ppf", domain=domain)
    expected_domain = tuple(
        float(np.nextafter(1.0 - endpoint, 1.0)) for endpoint in reversed(domain)
    )
    assert plan.dependencies[0].domain == expected_domain
    assert domains == []
    method = distribution.query_method("ppf", domain=domain)
    assert domains == [expected_domain]
    assert method(np.array([domain[0], 0.5, 0.7, domain[1]])) == pytest.approx(
        [-1.0, -1.0, -1.0, 0.0]
    )


class TestAffineDistribution(DistributionTestBase):
    def test_parent_roles_exposed_via_public_property(self) -> None:
        base = self.make_logistic_cdf_distribution()
        transformed = affine(base, scale=2.0, shift=1.0)

        assert transformed.parent_roles == ("base",)

    def test_negative_scale_exposes_cdf_and_pmf_entry_loops(self) -> None:
        base = self.make_discrete_point_pmf_distribution()
        transformed = affine(base, scale=-1.0, shift=0.0)

        view = characteristic_registry().view(transformed)
        cdf_loop = view.variants(CharacteristicName.CDF, CharacteristicName.CDF)[
            DEFAULT_ENTRY_COMPUTATION_LABEL
        ]
        pmf_loop = view.variants(CharacteristicName.PMF, CharacteristicName.PMF)[
            DEFAULT_ENTRY_COMPUTATION_LABEL
        ]

        assert cdf_loop.edge_kind() == "entry_loop"
        assert cdf_loop.edge_kind() == "entry_loop"
        assert pmf_loop.edge_kind() == "entry_loop"
        assert pmf_loop.edge_kind() == "entry_loop"

        cdf = transformed.query_method(CharacteristicName.CDF)
        assert cdf(0.0) == pytest.approx(1.0)
        assert cdf(-2.0) == pytest.approx(0.3)

    def test_includes_reachable_parent_characteristics(self) -> None:
        base = self.make_logistic_cdf_distribution()
        transformed = affine(base, scale=2.0, shift=1.0)

        assert {CharacteristicName.CDF}.issubset(transformed.entry_computations)
        view = characteristic_registry().view(transformed)
        cdf_loop = view.variants(CharacteristicName.CDF, CharacteristicName.CDF)[
            DEFAULT_ENTRY_COMPUTATION_LABEL
        ]
        assert cdf_loop.edge_kind() == "entry_loop"

    def test_with_sampling_strategy_preserves_concrete_type(self) -> None:
        base = self.make_logistic_cdf_distribution()
        transformed = affine(base, scale=2.0, shift=1.0)
        sampling_strategy = MockSamplingStrategy()

        clone = transformed.with_sampling_strategy(sampling_strategy)

        assert type(clone) is type(transformed)
        assert clone.sampling_strategy is sampling_strategy
        assert clone.scale == pytest.approx(transformed.scale)
        assert clone.shift == pytest.approx(transformed.shift)

    def test_with_computation_strategy_preserves_concrete_type(self) -> None:
        base = self.make_logistic_cdf_distribution()
        transformed = affine(base, scale=2.0, shift=1.0)
        computation_strategy = DefaultComputationStrategy(enable_caching=True)

        clone = transformed.with_computation_strategy(computation_strategy)

        assert type(clone) is type(transformed)
        assert clone.computation_strategy is computation_strategy
        assert clone.scale == pytest.approx(transformed.scale)
        assert clone.shift == pytest.approx(transformed.shift)

    def test_sample_uses_base_distribution_and_affine_transform(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = self.make_uniform_ppf_distribution()
        transformed = affine(base, scale=2.0, shift=-1.0)
        captured: dict[str, object] = {}

        def _fake_sample(n: int, distr: object, **options: object) -> object:
            captured["n"] = n
            captured["distr"] = distr
            captured["options"] = options
            return [0.0, 0.5, 1.0]

        monkeypatch.setattr(transformed.sampling_strategy, "sample", _fake_sample)
        samples = transformed.sample(3, token="test")

        assert captured["n"] == 3
        assert captured["distr"] is transformed.base_distribution
        assert captured["options"] == {"token": "test"}
        assert samples == pytest.approx([-1.0, 0.0, 1.0])

    def test_manual_methods_replace_builtin_affine_set(self) -> None:
        def _cdf(data: float, **_options: Any) -> float:
            return float(max(0.0, min(1.0, data)))

        def _ppf(data: float, **_options: Any) -> float:
            return float(data)

        base = StandaloneEuclideanUnivariateDistribution(
            kind=Kind.CONTINUOUS,
            entry_computations={
                CharacteristicName.CDF: AnalyticalComputation[float, float](
                    target=CharacteristicName.CDF,
                    func=cast(ComputationFunc[float, float], _cdf),
                ),
                CharacteristicName.PPF: AnalyticalComputation[float, float](
                    target=CharacteristicName.PPF,
                    func=cast(ComputationFunc[float, float], _ppf),
                ),
            },
            support=ContinuousSupport(0.0, 1.0),
        )

        def _custom_cdf(
            owner: object,
            sources: ResolvedSourceMethods,
        ) -> ComputationFunc[float, float]:
            assert hasattr(owner, "scale")
            assert hasattr(owner, "shift")
            base_cdf = cast(Method[float, float], sources["base"][CharacteristicName.CDF])
            scale = cast(float, owner.scale)
            shift = cast(float, owner.shift)

            def _transformed(data: float, **options: Any) -> float:
                return float(base_cdf((data - shift) / scale, **options))

            return cast(ComputationFunc[float, float], _transformed)

        methods: TransformationMethodSpecsMap = {
            CharacteristicName.CDF: {
                DEFAULT_ENTRY_COMPUTATION_LABEL: (
                    {"base": (CharacteristicName.CDF,)},
                    _custom_cdf,
                )
            }
        }

        transformed = affine(base, scale=2.0, shift=0.5, methods=methods)

        assert {CharacteristicName.CDF}.issubset(transformed.entry_computations)
        assert transformed.query_method(CharacteristicName.CDF)(0.5) == pytest.approx(0.0)
