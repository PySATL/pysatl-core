"""Public request semantics and lifetime of prepared conversion inputs."""

from __future__ import annotations

import gc
from typing import Any
from weakref import ReferenceType, ref

import numpy as np
import pytest

from pysatl_core import AnalyticalComputation, ComputationPolicy, DefaultComputationStrategy
from pysatl_core.distributions import strategies as strategies_module
from pysatl_core.distributions.computations.computation import (
    EvaluatorMethod,
    FittedComputationMethod,
    FitterMethod,
)
from pysatl_core.distributions.computations.options import (
    CharacteristicOption,
    ComputationOption,
    EdgeOptionsDescriptor,
)
from pysatl_core.distributions.distribution import Distribution
from pysatl_core.distributions.registry import CharacteristicRegistry
from pysatl_core.transformations import transformation_method as entries_module
from pysatl_core.transformations.lightweight_distribution import LightweightDistribution
from pysatl_core.transformations.operations.distributions.affine import AffineDistribution, affine
from pysatl_core.types import (
    TransformationMethodSpec,
    TransformationMethodSpecsMap,
    UnivariateContinuous,
)


@pytest.mark.parametrize("kind", ["fitter", "evaluator"])
@pytest.mark.parametrize("enable_caching", [False, True])
def test_conversion_inputs_honor_explicit_requests_and_keep_selected_entries(
    monkeypatch: pytest.MonkeyPatch, kind: str, enable_caching: bool
) -> None:
    registry = CharacteristicRegistry()
    registry.add_characteristic("A", is_definitive=True)
    registry.add_characteristic("C", is_definitive=False)
    monkeypatch.setattr(strategies_module, "characteristic_registry", lambda: registry)
    fits: list[tuple[str, Any, float, float]] = []
    contexts: list[Distribution] = []
    during_preparation: list[float] = []

    def entry(name: str, baseline: float) -> TransformationMethodSpec[Any, Any]:
        def factory(state: Any, sources: Any) -> FitterMethod:
            def fit(
                distribution: Distribution,
                domain: Any = None,
                offset: float = 0.0,
                bias: float = 0.0,
            ) -> Any:
                fits.append((name, domain, offset, bias))
                return FittedComputationMethod(
                    "A", (), lambda x, /, **kw: np.asarray(x) + baseline + offset + bias
                )

            return FitterMethod("A", (), fit)

        return TransformationMethodSpec(
            {},
            factory,
            mode="fit",
            options_descriptor=EdgeOptionsDescriptor(
                characteristic_options=(CharacteristicOption("bias", float, 0.0),),
                computation_options=(ComputationOption("offset", float, 0.0),),
            ),
        )

    def evaluate(distribution: Distribution, data: Any, **options: Any) -> Any:
        contexts.append(distribution)
        return distribution.entry_computations["A"]["first"](data)

    def fit_c(distribution: Distribution, **options: Any) -> Any:
        plan = distribution.explain_computation_path("A", variant_name="second")
        during_preparation.append(
            float(distribution.computation_strategy.prepare_plan(plan, distribution)(0.5))
        )
        during_preparation.append(
            float(distribution.query_method("A", computation_defaults={"offset": 0.4})(0.5))
        )
        return FittedComputationMethod("C", ("A",), lambda x, /, **kw: evaluate(distribution, x))

    conversion = (
        FitterMethod(
            "C",
            ("A",),
            fit_c,
            source_domains=lambda distribution, domain, options: {"A": domain},
        )
        if kind == "fitter"
        else EvaluatorMethod(
            "C",
            ("A",),
            evaluate,
            source_domains=lambda distribution, domain, options: {"A": domain},
        )
    )
    registry.add_computation(conversion)
    base = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={"A": AnalyticalComputation("A", lambda x, /, **kw: np.asarray(x))},
    )
    strategy = DefaultComputationStrategy(enable_caching=enable_caching)
    distribution = AffineDistribution(
        base,
        scale=1,
        computation_strategy=strategy,
        methods={"A": {"first": entry("first", 0.0), "second": entry("second", 10.0)}},
    )
    canonical_entries = distribution.entry_computations
    first = distribution.query_method("C", domain=(0, 1), computation_defaults={"offset": 3.0})
    second = distribution.query_method("C", domain=(0, 1), computation_defaults={"offset": -4.0})
    prepared_fits = list(fits)
    assert [first(0.5), second(0.5), first(0.5)] == pytest.approx([3.5, -3.5, 3.5])
    assert fits == prepared_fits
    assert during_preparation == pytest.approx([10.5, 0.9] * 2 if kind == "fitter" else [])

    context = contexts[0]
    selected = context.explain_computation_path("A")
    assert context.explain_computation_path("A", variant_name="first") is selected
    assert context.computation_strategy.prepare_plan(selected, context) is context.query_method("A")
    foreign = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={"A": AnalyticalComputation("A", lambda x, /, **kw: np.asarray(x) + 99)},
        computation_strategy=strategy,
    )
    with pytest.raises(ValueError, match="snapshot"):
        context.computation_strategy.prepare_plan(selected, foreign)
    changed = context.explain_computation_path("A", variant_name="second")
    assert changed.variant_name == "second"
    assert changed is not selected
    assert context.computation_strategy.prepare_plan(changed, context)(0.5) == pytest.approx(10.5)
    assert context.query_method("A", variant_name="second")(0.5) == pytest.approx(10.5)
    assert context.entry_computations["A"]["second"](0.5) == pytest.approx(10.5)
    assert context.query_method("A", selected.with_options(0, offset=0.6))(0.5) == pytest.approx(
        1.1
    )
    assert context.query_method("A", characteristic_options={"bias": 0.2})(0.5) == pytest.approx(
        0.7
    )
    assert context.entry_computations["A"]["first"](
        0.5, computation_defaults={"offset": 0.4}
    ) == pytest.approx(0.9)
    assert context.entry_computations["A"]["first"](2.5, domain=(2, 3)) == pytest.approx(2.5)
    assert fits[-1] == ("first", (2, 3), 0.0, 0.0)
    assert first(0.5) == pytest.approx(3.5)
    assert type(context) is type(distribution)
    assert context.bases is distribution.bases
    assert context.operation_state is distribution.operation_state
    assert distribution.computation_strategy is strategy
    assert distribution.entry_computations is canonical_entries
    assert canonical_entries["A"]["first"](0.5) == pytest.approx(0.5)


@pytest.mark.parametrize("variant,value", [("first", 0.25), ("second", 0.75)])
@pytest.mark.parametrize("enable_caching", [False, True])
def test_captured_entry_retains_execution_context_until_method_is_released(
    monkeypatch: pytest.MonkeyPatch, variant: str, value: float, enable_caching: bool
) -> None:
    registry = CharacteristicRegistry()
    registry.add_characteristic("A", is_definitive=True)
    registry.add_characteristic("C", is_definitive=False)
    monkeypatch.setattr(strategies_module, "characteristic_registry", lambda: registry)
    contexts: list[ReferenceType[Distribution]] = []

    def fit(distribution: Distribution, **options: Any) -> Any:
        contexts.append(ref(distribution))
        return FittedComputationMethod("C", ("A",), distribution.entry_computations["A"][variant])

    registry.add_computation(FitterMethod("C", ("A",), fit))
    base = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={"A": AnalyticalComputation("A", lambda x, /, **kw: np.asarray(x))},
    )
    distribution = AffineDistribution(
        base,
        scale=1,
        computation_strategy=DefaultComputationStrategy(enable_caching=enable_caching),
        methods={
            "A": {
                name: TransformationMethodSpec(
                    {},
                    lambda state, sources, result=result: (
                        lambda x, /, **kw: np.full_like(np.asarray(x, dtype=float), result)
                    ),
                )
                for name, result in (("first", 0.25), ("second", 0.75))
            }
        },
    )
    method = distribution.query_method("C")
    del base, distribution
    gc.collect()
    assert contexts[0]() is not None
    assert method(np.array([0.0, 1.0])) == pytest.approx([value, value])
    del method
    gc.collect()
    assert contexts[0]() is None


@pytest.mark.parametrize("copy_policy", [False, True])
def test_canonical_entry_adapter_keeps_weak_owner(copy_policy: bool) -> None:
    base = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={"cdf": AnalyticalComputation("cdf", lambda x, /, **kw: np.asarray(x))},
    )
    distribution = affine(base, scale=2)
    if copy_policy:
        distribution = distribution.with_computation_policy(ComputationPolicy())
    adapter = next(iter(distribution.entry_computations["cdf"].values()))
    owner_ref = ref(distribution)
    del distribution
    gc.collect()
    assert owner_ref() is None
    with pytest.raises(RuntimeError, match="distribution has been released"):
        adapter(0.5)


@pytest.mark.parametrize("enable_caching", [False, True])
def test_parent_conversion_keeps_local_strategy_and_defaults(
    monkeypatch: pytest.MonkeyPatch, enable_caching: bool
) -> None:
    registry = CharacteristicRegistry()
    registry.add_characteristic("A", is_definitive=True)
    registry.add_characteristic("B", is_definitive=False)
    monkeypatch.setattr(strategies_module, "characteristic_registry", lambda: registry)
    monkeypatch.setattr(entries_module, "characteristic_registry", lambda: registry)

    class LastLoopStrategy(DefaultComputationStrategy):
        @staticmethod
        def _pick_loop_edge(state: str, view: Any) -> Any:
            return tuple(view.variants(state, state).values())[-1]

    def fit_b(distribution: Distribution, offset: float = 0.0) -> Any:
        return FittedComputationMethod(
            "B", ("A",), lambda x, /, **kw: distribution.query_method("A")(x) + offset
        )

    registry.add_computation(
        FitterMethod("B", ("A",), fit_b),
        options_descriptor=EdgeOptionsDescriptor(
            computation_options=(ComputationOption("offset", float, 0.0),)
        ),
    )
    installed = LastLoopStrategy(
        enable_caching=enable_caching, computation_defaults={"offset": 4.0}
    )
    parent = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={
            "A": {
                "first": AnalyticalComputation("A", lambda x, /, **kw: np.asarray(x) + 1),
                "second": AnalyticalComputation("A", lambda x, /, **kw: np.asarray(x) + 2),
            }
        },
        computation_strategy=installed,
    )
    child = AffineDistribution(
        parent,
        scale=1,
        computation_strategy=DefaultComputationStrategy(enable_caching=enable_caching),
        methods={
            "C": {
                "evaluate": TransformationMethodSpec(
                    {"base": ("B",)}, lambda state, sources: sources["base"]["B"]
                )
            }
        },
    )
    plan = child.explain_computation_path("C")
    assert plan.dependencies[0].plan.source_plans[0].variant_name == "second"
    first = child.query_method("C")
    second = child.query_method("C", computation_defaults={"offset": 8.0})
    assert [first(1.0), second(1.0), first(1.0)] == pytest.approx([7.0, 11.0, 7.0])
    assert child.bases["base"] is parent
    assert parent.computation_strategy is installed


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("enable_caching", [False, True])
def test_prepare_plan_rejects_another_snapshot(deferred: bool, enable_caching: bool) -> None:
    strategy = DefaultComputationStrategy(enable_caching=enable_caching)

    def base(value: float) -> LightweightDistribution:
        return LightweightDistribution(
            distribution_type=UnivariateContinuous,
            entry_computations={"marker": AnalyticalComputation("marker", lambda **kw: value)},
            computation_strategy=strategy,
        )

    first: Distribution = base(1.0)
    second: Distribution = base(10.0)
    expected = 1.0
    if deferred:
        methods: TransformationMethodSpecsMap = {
            "marker": {
                "evaluate": TransformationMethodSpec(
                    {"base": ("marker",)},
                    lambda state, sources: lambda **kw: state.shift + sources["base"]["marker"](),
                )
            }
        }
        first = AffineDistribution(
            first, scale=1, shift=2, methods=methods, computation_strategy=strategy
        )
        second = AffineDistribution(
            second, scale=1, shift=20, methods=methods, computation_strategy=strategy
        )
        expected = 3.0
    plan = first.explain_computation_path("marker")
    with pytest.raises(ValueError, match="snapshot"):
        strategy.prepare_plan(plan, second)
    assert strategy.prepare_plan(plan, first)() == pytest.approx(expected)
    assert second.query_method("marker")() == pytest.approx(30.0 if deferred else 10.0)
