"""Run with: poetry run python examples/entry_computations.py."""

import numpy as np

from pysatl_core import (
    ComputationPolicy,
    DefaultComputationStrategy,
    FamilyName,
    ParametricFamilyRegister,
    configure_normal_family,
)
from pysatl_core.transformations.operations.distributions.mixture import FiniteMixtureDistribution

configure_normal_family()
family = ParametricFamilyRegister.get(FamilyName.NORMAL)
left = family.distribution(parametrization_name="meanStd", mu=-1.0, sigma=1.0)
right = family.distribution(parametrization_name="meanStd", mu=1.0, sigma=0.7)
mixture = FiniteMixtureDistribution(
    [(0.4, left), (0.6, right)],
    computation_strategy=DefaultComputationStrategy(enable_caching=True),
)
configured = mixture.with_computation_policy(ComputationPolicy({"cdf": ("fit", "evaluate")}))
plan = configured.explain_computation_path("cdf", domain=(-4, 4))
fitted = configured.query_method("cdf", domain=(-4, 4))
evaluated = mixture.query_method("cdf")
x = np.linspace(-4, 4, 101)
error = float(np.max(np.abs(fitted(x) - evaluated(x))))
assert plan.variant_name == "fit"
assert plan.mode == "fit"
assert fitted is configured.query_method("cdf", domain=(-4, 4))
assert error < 1e-6
print(f"Selected {plan.variant_name}; maximum observed CDF difference: {error:.3g}")
try:
    fitted(5.0)
except ValueError:
    print("Argument outside prepared coverage was rejected")
else:
    raise AssertionError("Expected a coverage error")
