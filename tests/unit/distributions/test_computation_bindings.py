"""Regression tests for conversion callbacks bound to selected inputs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import brentq

from pysatl_core import AnalyticalComputation, DefaultComputationStrategy
from pysatl_core.distributions import strategies as strategies_module
from pysatl_core.distributions.computations.computation import (
    EvaluatorMethod,
    FittedComputationMethod,
    FitterMethod,
)
from pysatl_core.distributions.computations.options import ComputationOption, EdgeOptionsDescriptor
from pysatl_core.distributions.distribution import Distribution
from pysatl_core.distributions.registry import CharacteristicRegistry
from pysatl_core.distributions.support import ContinuousSupport
from pysatl_core.transformations.lightweight_distribution import LightweightDistribution
from pysatl_core.types import UnivariateContinuous


@pytest.mark.parametrize("enable_caching", [False, True])
@pytest.mark.parametrize("kind", ["fitter", "evaluator"])
def test_lazy_conversion_retains_selected_upstream_options(
    monkeypatch: pytest.MonkeyPatch, enable_caching: bool, kind: str
) -> None:
    registry = CharacteristicRegistry()
    for name in ("pdf", "cdf", "ppf"):
        registry.add_characteristic(name, is_definitive=True)
    fits: list[float] = []
    contexts: list[Distribution] = []

    def fit_cdf(distribution: Distribution, loc: float = 0.0) -> Any:
        fits.append(loc)
        return FittedComputationMethod(
            "cdf", ("pdf",), lambda x, /, **kw: stats.norm.cdf(x, loc=loc)
        )

    def evaluate_ppf(distribution: Distribution, q: Any, **options: Any) -> Any:
        contexts.append(distribution)
        cdf = distribution.query_method("cdf")
        return brentq(lambda x: float(cdf(x)) - float(q), -20.0, 20.0)

    registry.add_computation(
        FitterMethod("cdf", ("pdf",), fit_cdf),
        options_descriptor=EdgeOptionsDescriptor(
            computation_options=(ComputationOption("loc", float, 0.0),)
        ),
    )

    def fit_ppf(distribution: Distribution, **options: Any) -> Any:
        return FittedComputationMethod(
            "ppf", ("cdf",), lambda q, /, **kw: evaluate_ppf(distribution, q)
        )

    registry.add_computation(
        FitterMethod("ppf", ("cdf",), fit_ppf)
        if kind == "fitter"
        else EvaluatorMethod("ppf", ("cdf",), evaluate_ppf)
    )
    for source, target in (("cdf", "pdf"), ("ppf", "cdf")):
        registry.add_computation(
            FitterMethod(target, (source,), lambda *a, **kw: pytest.fail("Unexpected conversion"))
        )
    monkeypatch.setattr(strategies_module, "characteristic_registry", lambda: registry)
    strategy = DefaultComputationStrategy(enable_caching=enable_caching)
    distribution = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={
            "pdf": AnalyticalComputation("pdf", lambda x, /, **kw: stats.norm.pdf(x))
        },
        support=ContinuousSupport(),
        computation_strategy=strategy,
    )
    plan = distribution.explain_computation_path("ppf")
    assert fits == []
    assert contexts == []
    positive = distribution.query_method("ppf", options=plan.with_options(0, loc=2.0))
    negative = distribution.query_method("ppf", options=plan.with_options(0, loc=-2.0))
    assert contexts == []
    assert fits == [2.0, -2.0]
    assert [positive(0.5), negative(0.5), positive(0.5)] == pytest.approx([2.0, -2.0, 2.0])
    assert fits == [2.0, -2.0]
    assert all(type(context) is type(distribution) for context in contexts)
    assert all(context.support is distribution.support for context in contexts)
    assert all(context.bases is distribution.bases for context in contexts)
    selected = contexts[0].explain_computation_path("cdf")
    assert contexts[0].computation_strategy.prepare_plan(selected, contexts[0]) is contexts[
        0
    ].query_method("cdf")
    cloned = contexts[0].with_sampling_strategy(None)
    assert cloned.query_method("cdf")(np.array([2.0])) == pytest.approx([0.5])
    cloned_plan = cloned.explain_computation_path("cdf")
    assert cloned.computation_strategy.prepare_plan(cloned_plan, cloned) is cloned.query_method(
        "cdf"
    )


@pytest.mark.parametrize("enable_caching", [False, True])
@pytest.mark.parametrize("kind", ["fitter", "evaluator"])
def test_lazy_multisource_conversion_retains_both_prepared_inputs(
    monkeypatch: pytest.MonkeyPatch, enable_caching: bool, kind: str
) -> None:
    registry = CharacteristicRegistry()
    for name in ("A", "B", "C"):
        registry.add_characteristic(name, is_definitive=name != "C")
    calls: list[float] = []

    def fit_b(distribution: Distribution, offset: float = 0.0) -> Any:
        calls.append(offset)
        a = distribution.query_method("A")
        return FittedComputationMethod("B", ("A",), lambda x, /, **kw: a(x) + offset)

    registry.add_computation(
        FitterMethod("B", ("A",), fit_b),
        options_descriptor=EdgeOptionsDescriptor(
            computation_options=(ComputationOption("offset", float, 0.0),)
        ),
    )
    registry.add_computation(
        FitterMethod("A", ("B",), lambda *a, **kw: pytest.fail("Unexpected conversion"))
    )

    def evaluate_c(distribution: Distribution, data: Any, **options: Any) -> Any:
        return distribution.query_method("A")(data) + distribution.query_method("B")(data)

    def fit_c(distribution: Distribution, **options: Any) -> Any:
        return FittedComputationMethod(
            "C", ("A", "B"), lambda x, /, **kw: evaluate_c(distribution, x)
        )

    registry.add_computation(
        FitterMethod("C", ("A", "B"), fit_c)
        if kind == "fitter"
        else EvaluatorMethod("C", ("A", "B"), evaluate_c)
    )
    monkeypatch.setattr(strategies_module, "characteristic_registry", lambda: registry)
    distribution = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={"A": AnalyticalComputation("A", lambda x, /, **kw: np.asarray(x))},
        computation_strategy=DefaultComputationStrategy(enable_caching=enable_caching),
    )
    first = distribution.query_method("C", computation_defaults={"offset": 3.0})
    second = distribution.query_method("C", computation_defaults={"offset": -4.0})
    assert first(np.array([1.0, 2.0])) == pytest.approx([5.0, 7.0])
    assert second(np.array([1.0, 2.0])) == pytest.approx([-2.0, 0.0])
    assert first(np.array([1.0, 2.0])) == pytest.approx([5.0, 7.0])
    assert calls == [3.0, -4.0]
