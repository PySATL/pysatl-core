"""Explicit global ownership without replacing canonical parent snapshots."""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Any
from weakref import ref

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import brentq

from pysatl_core import (
    AnalyticalComputation,
    ComputationPolicy,
    DefaultComputationStrategy,
    FittedComputationMethod,
    GlobalComputationStrategy,
    TransformationMethodSpec,
)
from pysatl_core.distributions import strategies as strategies_module
from pysatl_core.distributions.computations.computation import EvaluatorMethod, FitterMethod
from pysatl_core.distributions.computations.options import ComputationOption, EdgeOptionsDescriptor
from pysatl_core.distributions.distribution import Distribution
from pysatl_core.distributions.registry import CharacteristicRegistry
from pysatl_core.distributions.strategies import ComputationPlan, ComputationStrategy
from pysatl_core.distributions.support import ContinuousSupport
from pysatl_core.transformations.lightweight_distribution import LightweightDistribution
from pysatl_core.transformations.operations.distributions.affine import AffineDistribution
from pysatl_core.transformations.operations.distributions.mixture import FiniteMixtureDistribution
from pysatl_core.types import UnivariateContinuous


class ForbiddenStrategy(DefaultComputationStrategy):
    def explain_computation_path(self, *args: Any, **request: Any) -> ComputationPlan:
        pytest.fail("An installed parent strategy must not plan a global request")

    def prepare_plan(self, *args: Any, **request: Any) -> Any:
        pytest.fail("An installed parent strategy must not prepare a global request")


def _parent(*, strategy: Any = None) -> LightweightDistribution:
    return LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={
            "cdf": {
                "left": AnalyticalComputation("cdf", lambda x, /, **kw: stats.norm.cdf(x, loc=-2)),
                "right": AnalyticalComputation("cdf", lambda x, /, **kw: stats.norm.cdf(x, loc=2)),
            }
        },
        support=ContinuousSupport(),
        computation_strategy=strategy,
    )


@dataclass(frozen=True)
class IdentityPolicy(ComputationPolicy):
    left: Distribution | None = None
    planned: list[Distribution] = field(default_factory=list, compare=False)
    owners: list[Any] = field(default_factory=list, compare=False)
    prepared: list[tuple[Distribution, ComputationPlan, Any]] = field(
        default_factory=list, compare=False
    )

    def plan_parent(
        self,
        parent: Distribution,
        characteristic: str,
        *,
        owner: ComputationStrategy | None = None,
        **request: Any,
    ) -> ComputationPlan:
        self.planned.append(parent)
        self.owners.append(owner)
        request["variant_name"] = "left" if parent is self.left else "right"
        return super().plan_parent(parent, characteristic, owner=owner, **request)

    def prepare_parent(
        self,
        parent: Distribution,
        plan: ComputationPlan,
        *,
        owner: ComputationStrategy | None = None,
    ) -> Any:
        self.prepared.append((parent, plan, owner))
        return super().prepare_parent(parent, plan, owner=owner)


@pytest.mark.parametrize("strategy_type", [DefaultComputationStrategy, GlobalComputationStrategy])
def test_parent_policy_observes_canonical_snapshots_and_explicit_owner(strategy_type: Any) -> None:
    left, right = _parent(), _parent()
    installed = left.computation_strategy, right.computation_strategy
    owner = strategy_type(enable_caching=True)
    policy = IdentityPolicy(left=left)
    distribution = FiniteMixtureDistribution(
        [(0.5, left), (0.5, right)], computation_strategy=owner, computation_policy=policy
    )
    state = distribution.operation_state
    plan = distribution.explain_computation_path("cdf")
    assert [dependency.plan.variant_name for dependency in plan.dependencies] == ["left", "right"]
    assert all(
        actual is expected for actual, expected in zip(policy.planned, (left, right), strict=True)
    )
    expected_owner = owner if isinstance(owner, GlobalComputationStrategy) else None
    assert all(actual is expected_owner for actual in policy.owners)
    assert policy.prepared == []
    assert distribution.query_method("cdf")(np.array([0.0])) == pytest.approx([0.5])
    assert all(
        parent is expected and selected is dependency.plan and actual_owner is expected_owner
        for (parent, selected, actual_owner), expected, dependency in zip(
            policy.prepared, (left, right), plan.dependencies, strict=True
        )
    )
    assert distribution.operation_state is state
    for role, parent, strategy in zip(
        ("component_0", "component_1"), (left, right), installed, strict=True
    ):
        assert distribution.bases[role] is state.bases[role] is parent
        assert parent.computation_strategy is strategy


def _constant(state: Any, sources: Any) -> Any:
    return lambda data, **options: np.full_like(np.asarray(data, dtype=float), 0.25)


def test_unused_deep_ancestry_is_not_traversed() -> None:
    entry = AnalyticalComputation("cdf", lambda data, /, **kw: np.asarray(data))
    parent: LightweightDistribution | None = None
    for _ in range(1200):
        parent = LightweightDistribution(
            distribution_type=UnivariateContinuous,
            entry_computations={"cdf": entry},
            bases={} if parent is None else {"base": parent},
        )
    assert parent is not None
    owner = GlobalComputationStrategy()
    root = AffineDistribution(
        parent,
        scale=1,
        computation_strategy=owner,
        methods={
            "cdf": {"constant": TransformationMethodSpec({}, _constant)},
            "pdf": {
                "parent": TransformationMethodSpec(
                    {"base": ("cdf",)}, lambda state, sources: sources["base"]["cdf"]
                )
            },
        },
    )
    for _ in range(2):
        assert root.query_method("cdf")(0.25) == pytest.approx(0.25)
        assert root.query_method("pdf")(0.25) == pytest.approx(0.25)


def test_unused_parent_and_strategy_are_not_retained_by_global_owner() -> None:
    unused_strategy = DefaultComputationStrategy(enable_caching=True)
    parent = _parent(strategy=unused_strategy)
    owner = GlobalComputationStrategy()
    distribution = AffineDistribution(
        parent,
        scale=1,
        computation_strategy=owner,
        methods={"cdf": {"constant": TransformationMethodSpec({}, _constant)}},
    )
    parent_ref, strategy_ref, distribution_ref = (
        ref(parent),
        ref(unused_strategy),
        ref(distribution),
    )
    result = distribution.query_method("cdf")
    del parent, unused_strategy, distribution
    gc.collect()
    assert parent_ref() is None
    assert strategy_ref() is None
    assert distribution_ref() is None
    assert result(1.0) == pytest.approx(0.25)


def test_global_parent_conversion_uses_selected_inputs_without_changing_parent_strategy() -> None:
    installed = ForbiddenStrategy()
    parent = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={
            "pdf": AnalyticalComputation("pdf", lambda x, /, **kw: stats.norm.pdf(x))
        },
        support=ContinuousSupport(),
        computation_strategy=installed,
    )
    child = AffineDistribution(
        parent, scale=2, shift=1, computation_strategy=GlobalComputationStrategy()
    )
    plan = child.explain_computation_path("cdf", domain=(-1, 3))
    assert plan.dependencies[0].plan.steps[-1].edge_kind == "computation"
    data = np.array([-1.0, 1.0, 3.0])
    assert child.query_method("cdf", domain=(-1, 3))(data) == pytest.approx(
        stats.norm.cdf((data - 1) / 2), abs=1e-6
    )
    assert child.bases["base"] is parent
    assert child.operation_state.bases["base"] is parent
    assert parent.computation_strategy is installed


@pytest.mark.parametrize("kind", ["fitter", "evaluator"])
def test_global_lazy_conversion_keeps_its_own_selected_methods(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    registry = CharacteristicRegistry()
    for name in ("pdf", "cdf", "ppf"):
        registry.add_characteristic(name, is_definitive=True)
    calls: list[float] = []

    def fit_cdf(distribution: Distribution, loc: float = 0.0) -> Any:
        calls.append(loc)
        return FittedComputationMethod(
            "cdf", ("pdf",), lambda x, /, **kw: stats.norm.cdf(x, loc=loc)
        )

    def evaluate_ppf(distribution: Distribution, q: Any, **options: Any) -> Any:
        cdf = distribution.query_method("cdf")
        return brentq(lambda x: float(cdf(x)) - float(q), -20.0, 20.0)

    def fit_ppf(distribution: Distribution, **options: Any) -> Any:
        return FittedComputationMethod(
            "ppf", ("cdf",), lambda q, /, **kw: evaluate_ppf(distribution, q)
        )

    registry.add_computation(
        FitterMethod("cdf", ("pdf",), fit_cdf),
        options_descriptor=EdgeOptionsDescriptor(
            computation_options=(ComputationOption("loc", float, 0.0),)
        ),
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
    installed = ForbiddenStrategy()
    parent = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={
            "pdf": AnalyticalComputation("pdf", lambda x, /, **kw: stats.norm.pdf(x))
        },
        computation_strategy=installed,
    )
    owner = GlobalComputationStrategy(enable_caching=True)
    plan = owner.explain_computation_path("ppf", parent)
    first = owner.query_method("ppf", parent, options=plan.with_options(0, loc=2.0))
    second = owner.query_method("ppf", parent, options=plan.with_options(0, loc=-2.0))
    assert [first(0.5), second(0.5), first(0.5)] == pytest.approx([2.0, -2.0, 2.0])
    assert calls == [2.0, -2.0]
    assert parent.computation_strategy is installed
