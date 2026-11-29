"""Fit/evaluate lifecycle and public cache integration for #147, #150 and #151."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from pysatl_core import (
    AnalyticalComputation,
    ComputationPolicy,
    DefaultComputationStrategy,
    FittedComputationMethod,
    FitterMethod,
    TransformationMethodSpec,
)
from pysatl_core.distributions.support import ContinuousSupport, ExplicitTableDiscreteSupport
from pysatl_core.transformations.lightweight_distribution import LightweightDistribution
from pysatl_core.transformations.operations.distributions.affine import AffineDistribution
from pysatl_core.transformations.operations.distributions.binary.base import binary
from pysatl_core.transformations.operations.distributions.mixture import FiniteMixtureDistribution
from pysatl_core.types import (
    BinaryOperationName,
    ComputationFunc,
    TransformationMethodSpecsMap,
    UnivariateContinuous,
    UnivariateDiscrete,
)


def cdf_parent(calls: list[int], *, bounded: bool = False) -> LightweightDistribution:
    def cdf(data: Any, **options: Any) -> Any:
        calls.append(np.size(data))
        values = np.asarray(data, dtype=float)
        return np.clip((values + 1) / 2, 0, 1) if bounded else 1 / (1 + np.exp(-values))

    return LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={
            "cdf": AnalyticalComputation("cdf", cast(ComputationFunc[Any, Any], cdf))
        },
        support=ContinuousSupport(-1, 1) if bounded else ContinuousSupport(),
    )


@pytest.mark.parametrize("keyword", [False, True], ids=["positional", "keyword"])
def test_mixture_fit_is_deferred_reused_and_bounded(keyword: bool) -> None:
    calls: list[int] = []
    base = cdf_parent(calls)
    mixture = FiniteMixtureDistribution(
        [(0.4, base), (0.6, base)],
        computation_strategy=DefaultComputationStrategy(enable_caching=True),
        computation_policy=ComputationPolicy({"cdf": ("fit", "evaluate")}),
    )
    plan = mixture.explain_computation_path("cdf", domain=(-4, 4))
    assert plan.variant_name == "fit" and plan.mode == "fit"
    assert calls == []
    options = plan.with_options(0, n_grid=257)
    fitted = mixture.query_method("cdf", domain=(-4, 4), options=options)
    counts = calls.copy()
    assert counts == [257, 257]
    assert fitted is mixture.query_method("cdf", domain=(-4, 4), options=options)
    data = np.linspace(-4, 4, 65)
    assert (fitted(data=data) if keyword else fitted(data)) == pytest.approx(
        1 / (1 + np.exp(-data)), abs=2e-7
    )
    assert calls == counts
    assert np.all(np.diff(fitted(data)) >= 0)
    assert fitted(np.array([-4.0, 4.0])).shape == (2,)
    for value in (-4.01, 4.01, float("nan"), np.array([-4.01, 0.0]), np.array([0.0, np.nan])):
        with pytest.raises(ValueError, match="outside prepared domain"):
            if keyword:
                fitted(data=value)
            else:
                fitted(value)
    evaluated = mixture.entry_computations["cdf"]["evaluate"](0.0)
    assert evaluated == pytest.approx(fitted(0.0))
    assert len(calls) == len(counts) + 2
    assert mixture.entry_computations["cdf"]["fit"](0.0, domain=(-4, 4)) == pytest.approx(0.5)


def test_finite_support_supplies_fit_domain_and_unbounded_fit_falls_back() -> None:
    finite = cdf_parent([], bounded=True)
    mixture = FiniteMixtureDistribution(
        [(1.0, finite)], computation_policy=ComputationPolicy({"cdf": ("fit",)})
    )
    assert mixture.explain_computation_path("cdf").domain == (-1, 1)
    assert mixture.query_method("cdf")(np.array([-1.0, 1.0])) == pytest.approx([0, 1])
    infinite = FiniteMixtureDistribution(
        [(1.0, cdf_parent([]))], computation_policy=ComputationPolicy({"cdf": ("fit", "evaluate")})
    )
    assert infinite.explain_computation_path("cdf").variant_name == "evaluate"
    with pytest.raises(RuntimeError, match="finite domain"):
        infinite.query_method("cdf", variant_name="fit")


def test_parent_narrow_fit_falls_back_to_its_evaluator_for_wider_child_fit() -> None:
    base = cdf_parent([])
    prepared: list[bool] = []

    def evaluate(state: Any, parents: Any) -> Any:
        return parents["base"]["cdf"]

    def fit(state: Any, parents: Any) -> Any:
        def prepare(snapshot: Any, **options: Any) -> Any:
            prepared.append(True)
            return FittedComputationMethod("cdf", (), parents["base"]["cdf"])

        return FitterMethod("cdf", (), prepare)

    methods: TransformationMethodSpecsMap = {
        "cdf": {
            "narrow": TransformationMethodSpec(
                {"base": ("cdf",)}, fit, mode="fit", coverage=(-2, 2), requires_finite_domain=True
            ),
            "wide": TransformationMethodSpec({"base": ("cdf",)}, evaluate),
        }
    }
    parent = AffineDistribution(
        base,
        scale=1,
        methods=methods,
        computation_policy=ComputationPolicy({"cdf": ("narrow", "wide")}),
    )
    child = FiniteMixtureDistribution(
        [(1.0, parent)], computation_policy=ComputationPolicy({"cdf": ("fit",)})
    )
    plan = child.explain_computation_path("cdf", domain=(-4, 4))
    assert plan.variant_name == "fit"
    assert plan.dependencies[0].plan.variant_name == "wide"
    assert child.query_method("cdf", domain=(-4, 4))(0.0) == pytest.approx(0.5)
    assert prepared == []


def test_changing_fit_options_rebuilds_downstream_ppf() -> None:
    base = cdf_parent([], bounded=True)
    mixture = FiniteMixtureDistribution(
        [(1.0, base)],
        computation_strategy=DefaultComputationStrategy(enable_caching=True),
        computation_policy=ComputationPolicy({"cdf": ("fit",)}),
    )
    first = mixture.query_method("ppf", computation_defaults={"n_grid": 33})
    repeated = mixture.query_method("ppf", computation_defaults={"n_grid": 33})
    changed = mixture.query_method("ppf", computation_defaults={"n_grid": 65})
    assert first is repeated
    assert changed is not first
    assert changed(np.array([0.0, 0.5, 1.0])) == pytest.approx([-np.inf, 0, np.inf], abs=1e-3)


class PMFByRequest(DefaultComputationStrategy):
    def explain_computation_path(self, state: str, distr: Any, *args: Any, **kwargs: Any) -> Any:
        if state == "pmf":
            kwargs["variant_name"] = (
                "one" if kwargs.get("computation_defaults", {}).get("mass_at", 0) else "zero"
            )
        return super().explain_computation_path(state, distr, *args, **kwargs)


@pytest.mark.parametrize("kind", ["binary", "mixture"])
def test_public_requests_rebuild_discrete_tables_when_parent_variant_changes(kind: str) -> None:
    calls: list[int] = []

    def variant(point: int) -> AnalyticalComputation[Any, Any]:
        def pmf(data: Any, **options: Any) -> Any:
            calls.append(point)
            return np.asarray(np.asarray(data) == point, dtype=float)

        return AnalyticalComputation("pmf", cast(ComputationFunc[Any, Any], pmf))

    parent = LightweightDistribution(
        distribution_type=UnivariateDiscrete,
        entry_computations={"pmf": {"zero": variant(0), "one": variant(1)}},
        support=ExplicitTableDiscreteSupport([0.0, 1.0]),
        computation_strategy=PMFByRequest(enable_caching=True),
    )
    distribution = (
        binary(parent, parent, operation=BinaryOperationName.ADD)
        if kind == "binary"
        else FiniteMixtureDistribution([(0.5, parent), (0.5, parent)])
    )
    distribution = distribution.with_computation_strategy(
        DefaultComputationStrategy(enable_caching=True)
    )
    zero = distribution.query_method("pmf", computation_defaults={"mass_at": 0})
    assert zero(np.array([0.0])) == pytest.approx([1])
    one = distribution.query_method("pmf", computation_defaults={"mass_at": 1})
    at = 2 if kind == "binary" else 1
    assert one(np.array([float(at)])) == pytest.approx([1])
    count = len(calls)
    assert one is distribution.query_method("pmf", computation_defaults={"mass_at": 1})
    assert one(np.array([float(at)])) == pytest.approx([1])
    assert len(calls) == count
    assert zero(np.array([0.0])) == pytest.approx([1])


def test_native_component_support_boundaries_are_respected() -> None:
    from pysatl_core import FamilyName, configure_families_register

    family = configure_families_register().get(FamilyName.EXPONENTIAL)
    base = family(lambda_=1.0)
    mixture = FiniteMixtureDistribution(
        [(1.0, base)], computation_policy=ComputationPolicy({"cdf": ("fit",)})
    )
    fitted = mixture.query_method("cdf", domain=(-4, 4))
    assert fitted(np.array([-4.0, -1.0, 0.0])) == pytest.approx([0, 0, 0])
    assert fitted(1.0) == pytest.approx(1 - np.exp(-1), abs=1e-7)
    assert mixture.query_method("cdf", variant_name="evaluate")(-1.0) == pytest.approx(0.0)


def test_equivalent_fit_requests_reuse_bindings_of_derived_components() -> None:
    calls: list[int] = []
    parent = AffineDistribution(cdf_parent(calls), scale=2, shift=1)
    mixture = FiniteMixtureDistribution(
        [(1.0, parent)],
        computation_strategy=DefaultComputationStrategy(enable_caching=True),
        computation_policy=ComputationPolicy({"cdf": ("fit",)}),
    )
    first = mixture.query_method("cdf", domain=(-4, 4))
    assert calls == [513]
    assert first is mixture.query_method("cdf", domain=(-4, 4))
    assert calls == [513]
