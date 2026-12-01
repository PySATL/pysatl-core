"""The global alternative owns selection throughout an immutable snapshot tree."""

from __future__ import annotations

import gc
from dataclasses import replace
from typing import Any, cast
from weakref import ref

import numpy as np
import pytest
from scipy import stats

from pysatl_core import (
    AnalyticalComputation,
    ComputationPolicy,
    DefaultComputationStrategy,
    GlobalComputationStrategy,
    TransformationMethodSpec,
)
from pysatl_core.distributions.computations.options import ComputationOption, EdgeOptionsDescriptor
from pysatl_core.distributions.strategies import ComputationPlan
from pysatl_core.distributions.support import ContinuousSupport, ExplicitTableDiscreteSupport
from pysatl_core.transformations.lightweight_distribution import LightweightDistribution
from pysatl_core.transformations.operations.distributions.affine import AffineDistribution, affine
from pysatl_core.transformations.operations.distributions.binary.base import binary
from pysatl_core.transformations.operations.distributions.mixture import FiniteMixtureDistribution
from pysatl_core.transformations.operations.methods.affine import (
    default_affine_transformation_methods,
)
from pysatl_core.types import (
    DEFAULT_ENTRY_COMPUTATION_LABEL,
    BinaryOperationName,
    ComputationFunc,
    Kind,
    UnivariateContinuous,
    UnivariateDiscrete,
)
from tests.utils.mocks import StandaloneEuclideanUnivariateDistribution


class ForbiddenParentStrategy(DefaultComputationStrategy):
    def explain_computation_path(self, *args: Any, **kwargs: Any) -> ComputationPlan:
        raise AssertionError("The parent strategy must not choose a global plan")

    def prepare_plan(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("The parent strategy must not prepare a global plan")


class RecordingGlobalStrategy(GlobalComputationStrategy):
    def __init__(self) -> None:
        super().__init__(enable_caching=True)
        self.executed: list[ComputationPlan] = []

    def prepare_plan(self, plan: ComputationPlan, distr: Any) -> Any:
        self.executed.append(plan)
        return super().prepare_plan(plan, distr)


def normal() -> StandaloneEuclideanUnivariateDistribution:
    return StandaloneEuclideanUnivariateDistribution(
        kind=Kind.CONTINUOUS,
        entry_computations={
            name: AnalyticalComputation(
                name,
                cast(ComputationFunc[Any, Any], function),
            )
            for name, function in (
                ("pdf", stats.norm.pdf),
                ("cdf", stats.norm.cdf),
                ("ppf", stats.norm.ppf),
            )
        },
        support=ContinuousSupport(),
    )


def test_global_choice_bypasses_parent_strategy_and_preserves_parent_policy() -> None:
    forbidden = ForbiddenParentStrategy()
    parent = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={
            "cdf": {
                "first": AnalyticalComputation(
                    "cdf", lambda data, /, **kw: np.full_like(data, 0.25)
                ),
                "preferred": AnalyticalComputation(
                    "cdf", lambda data, /, **kw: np.full_like(data, 0.75)
                ),
            }
        },
        computation_strategy=forbidden,
        computation_policy=ComputationPolicy({"cdf": ("preferred", "first")}),
    )
    global_strategy = RecordingGlobalStrategy()
    child = AffineDistribution(parent, scale=1, computation_strategy=global_strategy)
    plan = child.explain_computation_path("cdf")
    assert plan.dependencies[0].plan.variant_name == "preferred"
    assert global_strategy.executed == []
    assert child.query_method("cdf")(np.array([0.5])) == pytest.approx([0.75])
    assert global_strategy.executed[0] is plan
    assert global_strategy.executed[1] is plan.dependencies[0].plan
    assert parent.computation_strategy is forbidden
    assert child.bases["base"] is parent
    with pytest.raises(AssertionError, match="parent strategy"):
        affine(parent, scale=1).query_method("cdf")


def test_affine_domain_chain_is_selected_and_executed_by_one_strategy() -> None:
    parent = normal().with_computation_strategy(ForbiddenParentStrategy())
    first = AffineDistribution(
        parent, scale=3, shift=1, computation_strategy=ForbiddenParentStrategy()
    )
    strategy = RecordingGlobalStrategy()
    final = AffineDistribution(first, scale=2, shift=10, computation_strategy=strategy)
    plan = final.explain_computation_path("pdf", domain=(8, 12))
    parent_plan = plan.dependencies[0].plan
    base_plan = parent_plan.dependencies[0].plan
    assert parent_plan.domain == (-1, 1)
    assert base_plan.domain == pytest.approx((-2 / 3, 0))
    assert strategy.executed == []
    data = np.array([8.0, 10.0, 12.0])
    assert final.query_method("pdf", domain=(8, 12))(data) == pytest.approx(
        stats.norm.pdf((data - 12) / 6) / 6
    )
    assert all(
        actual is expected
        for actual, expected in zip(strategy.executed, (plan, parent_plan, base_plan), strict=True)
    )


def test_nested_binary_and_mixture_survive_original_collection() -> None:
    base = normal()
    first = affine(base, scale=2, shift=1)
    summed = binary(first, first, operation=BinaryOperationName.ADD)
    strategy = GlobalComputationStrategy(enable_caching=True)
    final = FiniteMixtureDistribution([(0.4, first), (0.6, summed)], computation_strategy=strategy)
    weak = [ref(item) for item in (base, first, summed)]
    del base, first, summed
    gc.collect()
    assert all(item() is None for item in weak)
    data = np.array([-1.0, 0.0, 1.0])
    expected = 0.4 * stats.norm.cdf(data, loc=1, scale=2) + 0.6 * stats.norm.cdf(
        data, loc=2, scale=np.sqrt(8)
    )
    cdf = final.query_method("cdf")
    assert cdf(data) == pytest.approx(expected, abs=1e-7)
    assert final.sample(8).shape == (8,)
    weak_final = ref(final)
    del final
    gc.collect()
    assert weak_final() is None
    assert cdf(data) == pytest.approx(expected, abs=1e-7)


def test_shared_ancestor_keeps_branch_domains_variants_and_request_options() -> None:
    base = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={
            "cdf": {
                "left": AnalyticalComputation(
                    "cdf", lambda data, /, **kw: stats.norm.cdf(data, loc=-2)
                ),
                "right": AnalyticalComputation(
                    "cdf", lambda data, /, **kw: stats.norm.cdf(data, loc=2)
                ),
            }
        },
        support=ContinuousSupport(),
        computation_strategy=ForbiddenParentStrategy(),
    )
    default_spec = cast(
        TransformationMethodSpec[Any, Any],
        default_affine_transformation_methods(kind=Kind.CONTINUOUS, scale=1)["cdf"][
            DEFAULT_ENTRY_COMPUTATION_LABEL
        ],
    )
    descriptor = EdgeOptionsDescriptor(computation_options=(ComputationOption("side", int, 0),))

    def branch(shift: float, inverse: bool) -> AffineDistribution:
        def request(state: Any, domain: Any, role: str, characteristic: str, options: Any) -> Any:
            return {"variant_name": "right" if bool(options["side"]) != inverse else "left"}

        return AffineDistribution(
            base,
            scale=1,
            shift=shift,
            computation_strategy=ForbiddenParentStrategy(),
            methods={
                "cdf": {
                    "evaluate": replace(
                        default_spec, dependency_options=request, options_descriptor=descriptor
                    )
                }
            },
        )

    left, right = branch(-1, False), branch(1, True)
    assert left.bases["base"] is right.bases["base"]
    strategy = GlobalComputationStrategy(enable_caching=True)
    mixture = FiniteMixtureDistribution(
        [(0.25, left), (0.75, right)], computation_strategy=strategy
    )
    plan = mixture.explain_computation_path("cdf", domain=(-2, 2), computation_defaults={"side": 0})
    dependencies = [item.plan.dependencies[0] for item in plan.dependencies]
    assert [item.domain for item in dependencies] == [(-1, 3), (-3, 1)]
    assert [item.plan.variant_name for item in dependencies] == ["left", "right"]
    first = mixture.query_method("cdf", domain=(-2, 2), computation_defaults={"side": 0})
    changed = mixture.query_method("cdf", domain=(-2, 2), computation_defaults={"side": 1})
    assert first is mixture.query_method("cdf", domain=(-2, 2), computation_defaults={"side": 0})
    data = np.array([-1.0, 0.0, 1.0])
    assert first(data) == pytest.approx(
        0.25 * stats.norm.cdf(data, loc=-3) + 0.75 * stats.norm.cdf(data, loc=3)
    )
    assert changed(data) == pytest.approx(
        0.25 * stats.norm.cdf(data, loc=1) + 0.75 * stats.norm.cdf(data, loc=-1)
    )


def test_global_fit_reuse_and_upstream_option_invalidation() -> None:
    parent = LightweightDistribution(
        distribution_type=UnivariateContinuous,
        entry_computations={
            "cdf": AnalyticalComputation(
                "cdf", lambda data, /, **kw: np.clip((np.asarray(data) + 1) / 2, 0, 1)
            )
        },
        support=ContinuousSupport(-1, 1),
        computation_strategy=ForbiddenParentStrategy(),
    )
    mixture = FiniteMixtureDistribution(
        [(1.0, parent)],
        computation_strategy=GlobalComputationStrategy(enable_caching=True),
        computation_policy=ComputationPolicy({"cdf": ("fit",)}),
    )
    first = mixture.query_method("ppf", computation_defaults={"n_grid": 33})
    assert first is mixture.query_method("ppf", computation_defaults={"n_grid": 33})
    changed = mixture.query_method("ppf", computation_defaults={"n_grid": 65})
    assert changed is not first
    assert changed(np.array([0.0, 0.5, 1.0])) == pytest.approx([-np.inf, 0, np.inf], abs=1e-3)
    copied = mixture.with_sampling_strategy(None)
    assert copied.computation_strategy is not mixture.computation_strategy
    assert copied.query_method("cdf", domain=(-1, 1))(data=np.array([0.0])) == pytest.approx([0.5])


@pytest.mark.parametrize("operation", ["binary", "mixture"])
def test_global_discrete_tables_follow_selected_parent_methods(operation: str) -> None:
    base = LightweightDistribution(
        distribution_type=UnivariateDiscrete,
        entry_computations={
            "pmf": {
                "zero": AnalyticalComputation(
                    "pmf", lambda data, /, **kw: np.asarray(np.asarray(data) == 0, dtype=float)
                ),
                "one": AnalyticalComputation(
                    "pmf", lambda data, /, **kw: np.asarray(np.asarray(data) == 1, dtype=float)
                ),
            }
        },
        support=ExplicitTableDiscreteSupport([0, 1]),
        computation_strategy=ForbiddenParentStrategy(),
    )
    spec = cast(
        TransformationMethodSpec[Any, Any],
        default_affine_transformation_methods(kind=Kind.DISCRETE, scale=1)["pmf"][
            DEFAULT_ENTRY_COMPUTATION_LABEL
        ],
    )
    spec = replace(
        spec,
        options_descriptor=EdgeOptionsDescriptor(
            computation_options=(ComputationOption("mass_at", int, 0),)
        ),
        dependency_options=lambda state, domain, role, characteristic, options: {
            "variant_name": "one" if options["mass_at"] else "zero"
        },
    )
    parent = AffineDistribution(
        base,
        scale=1,
        methods={"pmf": {"evaluate": spec}},
        computation_strategy=ForbiddenParentStrategy(),
    )
    distribution = (
        binary(parent, parent, operation=BinaryOperationName.ADD)
        if operation == "binary"
        else FiniteMixtureDistribution([(0.5, parent), (0.5, parent)])
    )
    distribution = distribution.with_computation_strategy(
        GlobalComputationStrategy(enable_caching=True)
    )
    zero = distribution.query_method("pmf", computation_defaults={"mass_at": 0})
    one = distribution.query_method("pmf", computation_defaults={"mass_at": 1})
    point = 2 if operation == "binary" else 1
    assert zero(np.array([0])) == pytest.approx([1])
    assert one(np.array([point])) == pytest.approx([1])
    assert one is distribution.query_method("pmf", computation_defaults={"mass_at": 1})
    assert zero(np.array([0])) == pytest.approx([1])
