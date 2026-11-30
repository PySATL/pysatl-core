"""Conversion callbacks use one owner through queries and named entry adapters."""

from __future__ import annotations

import gc
from typing import Any
from weakref import ReferenceType, ref

import numpy as np
import pytest

from pysatl_core import (
    AnalyticalComputation,
    ComputationPolicy,
    FittedComputationMethod,
    GlobalComputationStrategy,
    TransformationMethodSpec,
)
from pysatl_core.distributions import strategies as strategies_module
from pysatl_core.distributions.computations.computation import EvaluatorMethod, FitterMethod
from pysatl_core.distributions.computations.options import (
    CharacteristicOption,
    ComputationOption,
    EdgeOptionsDescriptor,
)
from pysatl_core.distributions.distribution import Distribution
from pysatl_core.distributions.registry import CharacteristicRegistry
from pysatl_core.transformations import transformation_method as entries_module
from pysatl_core.transformations.lightweight_distribution import LightweightDistribution
from pysatl_core.transformations.operations.distributions.affine import AffineDistribution
from pysatl_core.types import UnivariateContinuous
from tests.unit.distributions.test_global_request_owner import ForbiddenStrategy


@pytest.mark.parametrize("kind", ["fitter", "evaluator"])
@pytest.mark.parametrize("enable_caching", [False, True])
def test_named_entries_keep_bindings_and_forward_explicit_changes_to_global_owner(
    monkeypatch: pytest.MonkeyPatch, kind: str, enable_caching: bool
) -> None:
    registry = CharacteristicRegistry()
    for name in ("cdf", "pdf"):
        registry.add_characteristic(name, is_definitive=True)
    monkeypatch.setattr(strategies_module, "characteristic_registry", lambda: registry)
    monkeypatch.setattr(entries_module, "characteristic_registry", lambda: registry)
    contexts: list[Distribution] = []
    fits: list[tuple[str, Any, float, float]] = []
    during_preparation: list[float] = []

    def entry(name: str, value: float) -> TransformationMethodSpec[Any, Any]:
        def factory(state: Any, sources: Any) -> FitterMethod:
            def fit(
                distribution: Distribution,
                domain: Any,
                offset: float = 0.0,
                bias: float = 0.0,
            ) -> FittedComputationMethod[Any, Any]:
                fits.append((name, domain, offset, bias))
                return FittedComputationMethod(
                    "cdf",
                    (),
                    lambda data, /, **kw: np.full_like(
                        np.asarray(data, dtype=float), value + offset + bias
                    ),
                )

            return FitterMethod("cdf", (), fit)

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
        return distribution.entry_computations["cdf"]["selected"](data)

    def fit_conversion(distribution: Distribution, **options: Any) -> Any:
        plan = distribution.explain_computation_path("cdf", variant_name="other")
        during_preparation.append(
            distribution.computation_strategy.prepare_plan(plan, distribution)(0.5)
        )
        during_preparation.append(
            distribution.query_method("cdf", computation_defaults={"offset": 0.4})(0.5)
        )
        return FittedComputationMethod(
            "pdf", ("cdf",), lambda data, /, **kw: evaluate(distribution, data)
        )

    registry.add_computation(
        FitterMethod(
            "pdf",
            ("cdf",),
            fit_conversion,
            source_domains=lambda distribution, domain, options: {"cdf": domain},
        )
        if kind == "fitter"
        else EvaluatorMethod(
            "pdf",
            ("cdf",),
            evaluate,
            source_domains=lambda distribution, domain, options: {"cdf": domain},
        ),
    )
    registry.add_computation(
        FitterMethod("cdf", ("pdf",), lambda *a, **kw: pytest.fail("Unexpected conversion"))
    )
    base = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={"cdf": AnalyticalComputation("cdf", lambda x, /, **kw: np.asarray(x))},
    )
    installed = ForbiddenStrategy()
    parent = AffineDistribution(
        base,
        scale=1,
        computation_strategy=installed,
        computation_policy=ComputationPolicy({"cdf": ("selected",)}),
        methods={"cdf": {"selected": entry("selected", 0.0), "other": entry("other", 0.8)}},
    )
    owner = GlobalComputationStrategy(enable_caching=enable_caching)
    root = AffineDistribution(
        parent,
        scale=1,
        computation_strategy=owner,
        methods={
            "dpdf": {
                "evaluate": TransformationMethodSpec(
                    {"base": ("pdf",)}, lambda state, sources: sources["base"]["pdf"]
                )
            }
        },
    )
    canonical_parent = root.bases["base"]
    canonical_entries = canonical_parent.entry_computations
    canonical_strategy = canonical_parent.computation_strategy
    first = root.query_method(
        "dpdf",
        domain=(0, 1),
        computation_defaults={"offset": 0.25},
        characteristic_options={"bias": 0.1},
    )
    second = root.query_method(
        "dpdf",
        domain=(0, 1),
        computation_defaults={"offset": 0.75},
        characteristic_options={"bias": 0.1},
    )
    prepared_fits = list(fits)
    assert [first(0.5), second(0.5), first(0.5)] == pytest.approx([0.35, 0.85, 0.35])
    assert fits == prepared_fits
    assert ("selected", (0, 1), 0.25, 0.1) in fits
    assert ("selected", (0, 1), 0.75, 0.1) in fits
    # Nested preparation still inherits the request's shared characteristic options.
    assert during_preparation == pytest.approx([0.9, 0.5] * 2 if kind == "fitter" else [])

    context = contexts[0]
    selected = context.explain_computation_path("cdf")
    assert context.explain_computation_path("cdf", variant_name="selected") is selected
    assert context.computation_strategy.prepare_plan(selected, context) is context.query_method(
        "cdf", variant_name="selected"
    )
    assert context.query_method("cdf")(0.5) == pytest.approx(0.35)
    assert context.entry_computations["cdf"]["other"](0.5) == pytest.approx(0.8)
    changed = context.explain_computation_path("cdf", variant_name="other")
    assert changed.variant_name == "other"
    assert changed is not selected
    assert context.computation_strategy.prepare_plan(changed, context)(0.5) == pytest.approx(0.8)
    assert context.entry_computations["cdf"]["selected"](
        0.5, computation_defaults={"offset": 0.4}
    ) == pytest.approx(0.4)
    assert context.query_method("cdf", selected.with_options(0, offset=0.6))(0.5) == pytest.approx(
        0.6
    )
    assert context.query_method("cdf", characteristic_options={"bias": 0.2})(0.5) == pytest.approx(
        0.2
    )
    assert context.entry_computations["cdf"]["selected"](2.5, domain=(2, 3)) == pytest.approx(0.0)
    assert fits[-1] == ("selected", (2, 3), 0.0, 0.0)
    assert first(0.5) == pytest.approx(0.35)
    assert type(context) is type(canonical_parent)
    assert context.bases is canonical_parent.bases
    assert context.operation_state is canonical_parent.operation_state
    assert parent.computation_strategy is installed
    assert canonical_parent.computation_strategy is canonical_strategy
    assert canonical_parent.entry_computations is canonical_entries
    with pytest.raises(pytest.fail.Exception, match="installed parent strategy"):
        canonical_entries["cdf"]["selected"](0.5)
    with pytest.raises(TypeError):
        context.entry_computations["cdf"]["other"] = canonical_entries["cdf"]["selected"]  # type: ignore[index]


@pytest.mark.parametrize("enable_caching", [False, True])
@pytest.mark.parametrize("variant,value", [("evaluate", 0.25), ("other", 0.75)])
def test_captured_named_entry_keeps_its_execution_view_alive(
    monkeypatch: pytest.MonkeyPatch, enable_caching: bool, variant: str, value: float
) -> None:
    registry = CharacteristicRegistry()
    for name in ("cdf", "pdf"):
        registry.add_characteristic(name, is_definitive=True)
    monkeypatch.setattr(strategies_module, "characteristic_registry", lambda: registry)
    monkeypatch.setattr(entries_module, "characteristic_registry", lambda: registry)
    views: list[ReferenceType[Distribution]] = []

    def fit(distribution: Distribution, **options: Any) -> Any:
        views.append(ref(distribution))
        # Retain only the source callable, not the callback's distribution.
        selected = distribution.entry_computations["cdf"][variant]
        return FittedComputationMethod("pdf", ("cdf",), selected)

    registry.add_computation(FitterMethod("pdf", ("cdf",), fit))
    registry.add_computation(
        FitterMethod("cdf", ("pdf",), lambda *a, **kw: pytest.fail("Unexpected conversion"))
    )
    base = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={"cdf": AnalyticalComputation("cdf", lambda x, /, **kw: np.asarray(x))},
    )
    parent = AffineDistribution(
        base,
        scale=1,
        computation_strategy=ForbiddenStrategy(),
        methods={
            "cdf": {
                name: TransformationMethodSpec(
                    {},
                    lambda state, sources, result=result: (
                        lambda data, /, **kw: np.full_like(np.asarray(data, dtype=float), result)
                    ),
                )
                for name, result in (("evaluate", 0.25), ("other", 0.75))
            }
        },
    )
    owner = GlobalComputationStrategy(enable_caching=enable_caching)
    method = owner.query_method("pdf", parent)
    del base, parent, owner
    gc.collect()
    assert views[0]() is not None
    assert method(np.array([0.0, 1.0])) == pytest.approx([value, value])
    del method
    gc.collect()
    assert views[0]() is None
