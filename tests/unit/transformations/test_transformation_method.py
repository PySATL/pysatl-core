"""Public regression tests for deferred entries, snapshots and policy delegation."""

from __future__ import annotations

import gc
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any
from weakref import ref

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
from pysatl_core.distributions import strategies as strategies_module
from pysatl_core.distributions.computations.descriptors import FitterDescriptor
from pysatl_core.distributions.computations.options import (
    CharacteristicOption,
    ComputationOption,
    EdgeOptionsDescriptor,
)
from pysatl_core.distributions.registry import CharacteristicRegistry, characteristic_registry
from pysatl_core.distributions.registry.graph import RegistryView
from pysatl_core.distributions.registry.graph_primitives import DEFAULT_COMPUTATION_KEY, EdgeMeta
from pysatl_core.distributions.strategies import ComputationPlan
from pysatl_core.distributions.support import ContinuousSupport
from pysatl_core.transformations.lightweight_distribution import LightweightDistribution
from pysatl_core.transformations.operations.distributions.affine import AffineDistribution, affine
from pysatl_core.transformations.operations.distributions.mixture import finite_mixture
from pysatl_core.types import UnivariateContinuous
from tests.unit.distributions.test_basic import DistributionTestBase


class RecordingStrategy(DefaultComputationStrategy):
    def __init__(self) -> None:
        super().__init__(enable_caching=True)
        self.requests: list[tuple[str, Any]] = []
        self.preparations: list[ComputationPlan] = []

    def explain_computation_path(
        self, state: str, distr: Any, *args: Any, **kwargs: Any
    ) -> ComputationPlan:
        self.requests.append((state, kwargs.get("domain")))
        return super().explain_computation_path(state, distr, *args, **kwargs)

    def prepare_plan(self, plan: ComputationPlan, distr: Any) -> Any:
        self.preparations.append(plan)
        return super().prepare_plan(plan, distr)


class LastLoopStrategy(DefaultComputationStrategy):
    @staticmethod
    def _pick_loop_edge(state: str, view: RegistryView) -> EdgeMeta | None:
        loops = tuple(view.variants(state, state).values())
        return loops[-1] if loops else None


@pytest.mark.parametrize(
    ("strategy", "value"), [(DefaultComputationStrategy(), 0.25), (LastLoopStrategy(), 0.75)]
)
def test_parent_strategy_selects_its_own_variant(strategy: Any, value: float) -> None:
    base = LightweightDistribution(
        distribution_type=DistributionTestBase().make_logistic_cdf_distribution().distribution_type,
        entry_computations={
            "cdf": {
                "first": AnalyticalComputation("cdf", lambda *a, **kw: np.asarray(0.25)),
                "last": AnalyticalComputation("cdf", lambda *a, **kw: np.asarray(0.75)),
            }
        },
        computation_strategy=strategy,
    )
    child = affine(base, scale=1)
    plan = child.explain_computation_path("cdf")
    assert plan.dependencies[0].plan.variant_name == ("last" if value == 0.75 else "first")
    assert child.query_method("cdf")(0.0) == pytest.approx(value)
    assert plan.variant_name is not None
    assert child.entry_computations["cdf"][plan.variant_name](0.0) == pytest.approx(value)


def test_affine_chain_delegates_domains_and_prepares_only_after_explanation() -> None:
    z = DistributionTestBase().make_uniform_pdf_distribution()
    z_strategy = RecordingStrategy()
    z = z.with_computation_strategy(z_strategy)
    x_strategy = RecordingStrategy()
    x = AffineDistribution(z, scale=3, shift=1, computation_strategy=x_strategy)
    y = affine(x, scale=2, shift=10)
    assert z_strategy.requests == x_strategy.requests == []
    plan = y.explain_computation_path("pdf", domain=(8, 12))
    assert plan.dependencies[0].domain == (-1, 1)
    assert plan.dependencies[0].plan.dependencies[0].domain == pytest.approx((-2 / 3, 0))
    assert x_strategy.preparations == z_strategy.preparations == []
    pdf = y.query_method("pdf", domain=(8, 12))
    assert x_strategy.preparations == [plan.dependencies[0].plan]
    assert z_strategy.preparations == [plan.dependencies[0].plan.dependencies[0].plan]
    assert np.asarray(pdf(np.array([8.0, 10.0, 12.0]))).shape == (3,)


def test_factory_receives_explicit_state_and_effective_dependency_options() -> None:
    base = DistributionTestBase().make_uniform_pdf_distribution()
    calls: list[Any] = []

    def factory(state: Any, sources: Any) -> Any:
        calls.append(state)
        return lambda data, **kw: state.scale * sources["base"]["pdf"](data)

    def parent_options(
        state: Any, domain: Any, role: str, characteristic: str, effective: Any
    ) -> Mapping[str, Any]:
        return {"computation_defaults": {"unused": effective["bias"]}, "domain": domain}

    strategy = RecordingStrategy()
    base = base.with_computation_strategy(strategy)
    spec: TransformationMethodSpec[Any, Any] = TransformationMethodSpec(
        {"base": ("pdf",)},
        factory,
        dependency_options=parent_options,
        options_descriptor=EdgeOptionsDescriptor(
            characteristic_options=(CharacteristicOption("bias", float, 0.5),)
        ),
    )
    child = AffineDistribution(base, scale=2, methods={"pdf": {"evaluate": spec}})
    plan = child.explain_computation_path(
        "pdf", domain=(0, 1), characteristic_options={"bias": 0.75}
    )
    assert calls == []
    child.query_method("pdf", domain=(0, 1), characteristic_options={"bias": 0.75})(np.array([0.5]))
    assert calls == [child.operation_state]
    assert plan.dependencies[0].domain == (0, 1)
    assert strategy.preparations[0] is plan.dependencies[0].plan


def test_multisource_explanation_contains_the_executed_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = CharacteristicRegistry()
    registry.add_characteristic("A", is_definitive=True)
    registry.add_characteristic("B", is_definitive=True)
    registry.add_characteristic("C", is_definitive=False)
    for source, target in (("A", "B"), ("B", "A")):
        registry.add_computation(
            FitterMethod(target, (source,), lambda *a, **kw: pytest.fail("Unexpected conversion"))
        )

    def fit_c(distribution: Any, **options: Any) -> Any:
        a = distribution.query_method("A")
        b = distribution.query_method("B")
        return FittedComputationMethod("C", ("A", "B"), lambda x, /, **kw: a(x) + b(x))

    registry.add_computation(
        FitterMethod(
            "C",
            ("A", "B"),
            fit_c,
            source_domains=lambda distribution, domain, options: {"A": domain, "B": (0.0, 1.0)},
        )
    )
    monkeypatch.setattr(strategies_module, "characteristic_registry", lambda: registry)
    parent_strategy = RecordingStrategy()
    base = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={
            "cdf": {"exact": AnalyticalComputation("cdf", lambda x, /, **kw: np.asarray(x))},
            "pdf": {"constant": AnalyticalComputation("pdf", lambda x, /, **kw: np.ones_like(x))},
        },
        support=ContinuousSupport(0, 1),
        computation_strategy=parent_strategy,
    )
    bindings: list[str] = []

    def bind(state: Any, parents: Any) -> Any:
        bindings.extend(parents["base"])
        return next(iter(parents["base"].values()))

    child_strategy = RecordingStrategy()
    child = AffineDistribution(
        base,
        scale=1,
        computation_strategy=child_strategy,
        methods={
            "A": {"from_cdf": TransformationMethodSpec({"base": ("cdf",)}, bind)},
            "B": {"from_pdf": TransformationMethodSpec({"base": ("pdf",)}, bind)},
        },
    )
    plan = child.explain_computation_path("C", domain=(0.25, 0.75))
    assert plan.dependencies == ()
    assert [
        [(p.role, p.characteristic) for p in source.dependencies] for source in plan.source_plans
    ] == [[("base", "cdf")], [("base", "pdf")]]
    assert [(p.target, p.variant_name) for p in plan.source_plans] == [
        ("A", "from_cdf"),
        ("B", "from_pdf"),
    ]
    assert [p.domain for p in plan.source_plans] == [(0.25, 0.75), (0, 1)]
    assert [p.dependencies[0].plan.variant_name for p in plan.source_plans] == ["exact", "constant"]
    assert [p.dependencies[0].domain for p in plan.source_plans] == [(0.25, 0.75), (0, 1)]
    assert plan.source_plan is plan.source_plans[0]
    assert bindings == []
    assert parent_strategy.preparations == []
    assert child_strategy.preparations == []

    result = child.query_method("C", domain=(0.25, 0.75))
    assert all(
        actual is expected
        for actual, expected in zip(
            child_strategy.preparations[:3], (plan, *plan.source_plans), strict=True
        )
    )
    assert all(
        actual is source.dependencies[0].plan
        for actual, source in zip(parent_strategy.preparations, plan.source_plans, strict=True)
    )
    assert bindings == ["cdf", "pdf"]
    assert result(np.array([0.5])) == pytest.approx([1.5])


def test_converted_parent_characteristics_expand_entries_without_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = DistributionTestBase().make_uniform_pdf_distribution()
    fits: list[str] = []
    original = FitterMethod.prepare

    def track(method: Any, *args: Any, **kwargs: Any) -> Any:
        fits.append(method.target)
        return original(method, *args, **kwargs)

    monkeypatch.setattr(FitterMethod, "prepare", track)
    child = affine(base, scale=2, shift=1)
    assert {"pdf", "cdf", "ppf"}.issubset(child.entry_computations)
    plan = child.explain_computation_path("cdf")
    assert plan.dependencies[0].plan.steps[-1].edge_kind == "computation"
    assert fits == []
    assert child.query_method("cdf")(2.0) == pytest.approx(0.5, abs=1e-3)
    assert fits


def test_nested_snapshots_survive_collection_and_sampling() -> None:
    base = DistributionTestBase().make_uniform_ppf_distribution()
    first = affine(base, scale=3, shift=1)
    second = finite_mixture([(0.5, first), (0.5, affine(base, scale=2))])
    final = affine(second, scale=2, shift=10)
    weak = [ref(item) for item in (base, first, second)]
    del base, first, second
    gc.collect()
    assert all(item() is None for item in weak)
    values = final.query_method("cdf")(np.array([8.0, 20.0]))
    assert values == pytest.approx([0.0, 1.0], abs=1e-3)
    samples = final.sample(12)
    assert samples.size == 12
    assert np.all((samples >= 10) & (samples <= 18))


@pytest.mark.parametrize("copy_policy", [False, True])
def test_canonical_entry_adapter_does_not_retain_its_owner(copy_policy: bool) -> None:
    base = DistributionTestBase().make_uniform_ppf_distribution()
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


def test_unknown_roles_and_missing_characteristics_fail_before_factories() -> None:
    base = DistributionTestBase().make_uniform_ppf_distribution()

    def forbidden(*args: Any) -> Any:
        pytest.fail("Factory cannot run during construction or planning")

    with pytest.raises(ValueError, match="Unknown parent roles"):
        affine(base, scale=1, methods={"custom": {"evaluate": ({"absent": ("pdf",)}, forbidden)}})
    with pytest.raises(RuntimeError, match="no entry computations"):
        affine(
            base, scale=1, methods={"custom": {"evaluate": ({"base": ("unavailable",)}, forbidden)}}
        )


def test_cycles_across_different_snapshot_strategies_fail_explicitly() -> None:
    base = DistributionTestBase().make_uniform_pdf_distribution()
    first = affine(base, scale=1)
    second = affine(first, scale=1)
    a = LightweightDistribution.from_distribution(first)
    b = LightweightDistribution.from_distribution(second)
    b._computation_strategy = RecordingStrategy()
    assert type(a.computation_strategy) is not type(b.computation_strategy)
    a._bases = MappingProxyType({"base": b})
    b._bases = MappingProxyType({"base": a})
    with pytest.raises(RuntimeError, match="Cycle detected"):
        a.explain_computation_path("pdf")


def test_policy_is_immutable_and_clone_reuses_snapshots() -> None:
    names = ["second", "first"]
    policy = ComputationPolicy({"cdf": names})
    names.reverse()
    assert policy.preferred_variants["cdf"] == ("second", "first")
    with pytest.raises(TypeError):
        policy.preferred_variants["cdf"] = ("first",)  # type: ignore[index]
    child = affine(DistributionTestBase().make_uniform_ppf_distribution(), scale=1)
    clone = child.with_computation_policy(policy)
    assert clone.bases is child.bases
    assert clone is not child
    assert clone.computation_policy is policy
    assert (
        clone.with_computation_strategy(DefaultComputationStrategy()).computation_policy is policy
    )


@pytest.mark.parametrize("slots", [False, True], ids=["dict", "slots"])
def test_sampling_strategy_clone_deepcopies_custom_computation_state(slots: bool) -> None:
    class CustomStrategy(DefaultComputationStrategy):
        def __init__(self) -> None:
            super().__init__(enable_caching=True, computation_defaults={"nested": [1]})
            self.settings = {"iterations": [10]}
            self.settings_alias = self.settings
            self.self_reference = self

    class SlottedStrategy(CustomStrategy):
        __slots__ = ("settings",)

    strategy = SlottedStrategy() if slots else CustomStrategy()
    distribution = affine(DistributionTestBase().make_uniform_pdf_distribution(), scale=1)
    distribution = distribution.with_computation_strategy(strategy)
    assert distribution.query_method("cdf")(np.array([0.5])) == pytest.approx([0.5])
    original_cache = dict(strategy._cache)
    original_paths = dict(strategy._path_cache)
    assert original_cache and original_paths

    clone = distribution.with_sampling_strategy(None)
    copied = clone.computation_strategy
    assert isinstance(copied, CustomStrategy)
    assert type(copied) is type(strategy)
    assert copied is not strategy
    assert copied.settings is not strategy.settings
    assert copied.settings_alias is copied.settings
    assert copied.self_reference is copied
    copied.settings["iterations"].append(20)
    copied._computation_defaults["nested"].append(2)
    assert strategy.settings == {"iterations": [10]}
    assert strategy._computation_defaults["nested"] == [1]
    assert copied._cache == {}
    assert copied._path_cache == {}
    assert copied._resolving == {}
    assert copied._char_options_stack == []
    assert strategy._cache == original_cache
    assert strategy._path_cache == original_paths
    assert clone.query_method("cdf")(np.array([0.5])) == pytest.approx([0.5])


def test_specification_identity_is_validated() -> None:
    base = DistributionTestBase().make_uniform_pdf_distribution()
    invalid_fields: list[dict[str, Any]] = [{"target": "cdf"}, {"variant_name": "other"}]
    for kwargs in invalid_fields:
        spec: TransformationMethodSpec[Any, Any] = TransformationMethodSpec(
            {"base": ("pdf",)}, lambda *a: lambda *a, **kw: 1.0, **kwargs
        )
        with pytest.raises(ValueError, match="does not match"):
            affine(base, scale=1, methods={"pdf": {"evaluate": spec}})
    with pytest.raises(ValueError, match="Execution mode"):
        TransformationMethodSpec({}, lambda *a: lambda *a, **kw: 1.0, mode="solver")  # type: ignore[arg-type]


def test_dependency_options_are_resolved_by_parent_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = DistributionTestBase().make_uniform_pdf_distribution()
    path = characteristic_registry().view(base).find_path("pdf", "cdf")
    assert path is not None
    parent_options = {0: path[0].options_descriptor.with_values(limit=37)}
    prepared_options: list[dict[str, Any]] = []
    original = FitterMethod.prepare

    def track(method: Any, *args: Any, **kwargs: Any) -> Any:
        prepared_options.append(kwargs)
        return original(method, *args, **kwargs)

    monkeypatch.setattr(FitterMethod, "prepare", track)
    spec: TransformationMethodSpec[Any, Any] = TransformationMethodSpec(
        {"base": ("cdf",)},
        lambda state, parents: parents["base"]["cdf"],
        dependency_options=lambda *args: {"options": parent_options},
    )
    child = AffineDistribution(base, scale=1, methods={"cdf": {"evaluate": spec}})
    plan = child.explain_computation_path("cdf", domain=(0.1, 0.9))
    assert prepared_options == []
    assert plan.dependencies[0].plan.steps[0].edge_kind == "computation"
    assert child.query_method("cdf", domain=(0.1, 0.9))(np.array([0.5])) == pytest.approx(
        [0.5], abs=1e-3
    )
    assert prepared_options[0]["limit"] == 37


def test_selected_label_is_preserved_when_variants_share_a_callable() -> None:
    source = DistributionTestBase().make_logistic_cdf_distribution()
    shared = next(iter(source.entry_computations["cdf"].values()))
    base = LightweightDistribution(
        distribution_type=source.distribution_type,
        entry_computations={"cdf": {"first": shared, "last": shared}},
        computation_strategy=LastLoopStrategy(),
    )
    child = affine(base, scale=1)
    assert child.explain_computation_path("cdf").dependencies[0].plan.variant_name == "last"
    assert child.query_method("cdf")(0.0) == pytest.approx(0.5)


def test_materialized_quantiles_survive_original_tree_collection() -> None:
    from pysatl_core.transformations.approximations.linear_interpolations.ppf import (
        PPFMonotoneSplineApproximation,
    )

    base = DistributionTestBase().make_uniform_ppf_distribution()
    derived = affine(base, scale=3, shift=1)
    materialized = derived.approximate(
        {"ppf": PPFMonotoneSplineApproximation(n_grid=33, lower_limit=0.0, upper_limit=1.0)}
    )
    assert materialized.bases == {}
    final = affine(materialized, scale=2)
    weak = [ref(item) for item in (base, derived, materialized)]
    del base, derived, materialized
    gc.collect()
    assert all(item() is None for item in weak)
    assert final.query_method("ppf")(np.array([0.0, 0.5, 1.0])) == pytest.approx([2, 5, 8])
    samples = final.sample(10)
    assert np.all((samples >= 2) & (samples <= 8))


def test_binary_snapshot_retains_operation_after_originals_are_collected() -> None:
    from pysatl_core.transformations.operations.distributions.binary.base import binary
    from pysatl_core.types import BinaryOperationName

    base = DistributionTestBase().make_uniform_ppf_distribution()
    left = affine(base, scale=1, shift=1)
    combined = binary(left, left, operation=BinaryOperationName.ADD)
    final = affine(combined, scale=2)
    weak = [ref(item) for item in (base, left, combined)]
    del base, left, combined
    gc.collect()
    assert all(item() is None for item in weak)
    assert final.query_method("cdf")(6.0) == pytest.approx(0.5, abs=1e-3)
    samples = final.sample(3)
    assert np.all((samples >= 4) & (samples <= 8))


@pytest.mark.parametrize("radius", [2, 3, None])
@pytest.mark.parametrize("step_h", [None, 0.02])
def test_conversion_declares_its_source_coverage(
    monkeypatch: pytest.MonkeyPatch, radius: int | None, step_h: float | None
) -> None:
    registry = CharacteristicRegistry()
    registry.add_characteristic("cdf", is_definitive=True)
    registry.add_characteristic("pdf", is_definitive=True)
    selected_radius = radius or 3
    for width in (selected_radius, 5 - selected_radius):

        def required_domains(
            distribution: Any, domain: Any, options: Any, width: int = width
        ) -> dict[str, Any]:
            h = options["h"]
            return {"cdf": (domain[0] - width * h, domain[1] + width * h)}

        def fit(distribution: Any, h: float = 0.01, width: int = width) -> Any:
            cdf = distribution.query_method("cdf")
            return FittedComputationMethod(
                "pdf",
                ("cdf",),
                lambda x, /, **kw: (
                    (cdf(np.asarray(x) + width * h) - cdf(np.asarray(x) - width * h))
                    / (2 * width * h)
                ),
            )

        descriptor = FitterDescriptor(
            name=f"central_{width}h",
            target="pdf",
            sources=("cdf",),
            fitter=fit,
            computation_options=(ComputationOption("h", float, 0.01),),
            source_domains=required_domains if radius is not None else None,
        )
        registry.add_computation(
            descriptor.to_computation_method(),
            label=DEFAULT_COMPUTATION_KEY if width == selected_radius else descriptor.name,
            options_descriptor=descriptor.to_options_descriptor(),
        )
    registry.add_computation(
        FitterMethod("cdf", ("pdf",), lambda *a, **kw: pytest.fail("Unexpected reverse conversion"))
    )
    monkeypatch.setattr(strategies_module, "characteristic_registry", lambda: registry)

    base = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={
            "cdf": AnalyticalComputation("cdf", lambda x, /, **kw: np.clip(x, 0, 1))
        },
        support=ContinuousSupport(0, 1),
    )
    prepared_domains: list[Any] = []

    def entry_factory(state: Any, parents: Any) -> FitterMethod:
        def prepare(distribution: Any, **options: Any) -> Any:
            prepared_domains.append(options["domain"])
            return FittedComputationMethod("cdf", (), parents["base"]["cdf"])

        return FitterMethod("cdf", (), prepare)

    child = AffineDistribution(
        base,
        scale=1,
        methods={
            "cdf": {
                "fit": TransformationMethodSpec(
                    {"base": ("cdf",)}, entry_factory, mode="fit", requires_finite_domain=True
                )
            }
        },
    )
    initial = child.explain_computation_path("pdf", domain=(0.6, 0.7))
    options = initial.with_options(0, h=step_h) if step_h is not None else None
    plan = child.explain_computation_path("pdf", domain=(0.6, 0.7), options=options)
    h = step_h if step_h is not None else 0.01
    expected = (0.6 - radius * h, 0.7 + radius * h) if radius is not None else (0, 1)
    assert plan.steps[0].method_name == f"central_{selected_radius}h"
    assert plan.source_plan is not None
    assert plan.source_plan.domain == pytest.approx(expected)
    assert prepared_domains == []

    pdf = child.query_method("pdf", domain=(0.6, 0.7), options=options)
    assert prepared_domains == [pytest.approx(expected)]
    assert pdf(np.array([0.6, 0.7])) == pytest.approx([1.0, 1.0])
