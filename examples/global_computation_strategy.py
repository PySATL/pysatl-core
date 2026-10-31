"""Choose a global request owner while keeping parent snapshots and policies."""

from typing import Any

import numpy as np

from pysatl_core import (
    ComputationPolicy,
    DefaultComputationStrategy,
    FamilyName,
    GlobalComputationStrategy,
    ParametricFamilyRegister,
    configure_normal_family,
)
from pysatl_core.distributions.strategies import ComputationPlan
from pysatl_core.transformations.operations.distributions.mixture import FiniteMixtureDistribution


class RejectParentRequests(DefaultComputationStrategy):
    def explain_computation_path(self, *args: Any, **kwargs: Any) -> ComputationPlan:
        raise AssertionError("A parent strategy was consulted")


configure_normal_family()
family = ParametricFamilyRegister.get(FamilyName.NORMAL)
left = family.distribution(parametrization_name="meanStd", mu=-1.0, sigma=1.0)
right = family.distribution(parametrization_name="meanStd", mu=1.0, sigma=0.7)
parent_strategies = (RejectParentRequests(), RejectParentRequests())
left = left.with_computation_strategy(parent_strategies[0])
right = right.with_computation_strategy(parent_strategies[1])
mixture = FiniteMixtureDistribution(
    [(0.4, left), (0.6, right)],
    computation_strategy=GlobalComputationStrategy(enable_caching=True),
    computation_policy=ComputationPolicy({"cdf": ("fit", "evaluate")}),
)
plan = mixture.explain_computation_path("cdf", domain=(-4, 4))
fitted = mixture.query_method("cdf", domain=(-4, 4))
evaluated = mixture.entry_computations["cdf"]["evaluate"]
data = np.linspace(-4, 4, 101)
error = float(np.max(np.abs(fitted(data) - evaluated(data))))
assert plan.variant_name == "fit"
assert fitted is mixture.query_method("cdf", domain=(-4, 4))
assert all(
    parent.computation_strategy is strategy
    for parent, strategy in zip(mixture.bases.values(), parent_strategies, strict=True)
)
assert error < 1e-6
print(f"Global strategy selected {plan.variant_name}; maximum CDF difference: {error:.3g}")
