"""Common request owner over canonical distribution snapshots."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pysatl_core.distributions.strategies import ComputationPlan, DefaultComputationStrategy

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pysatl_core.distributions.computations.computation import ComputationMethodUnion
    from pysatl_core.distributions.distribution import Distribution
    from pysatl_core.types import Method


class GlobalComputationStrategy(DefaultComputationStrategy):
    """Choose and prepare a request across the existing snapshot ancestry.

    The common owner deliberately bypasses parent computation strategies and
    their strategy-level defaults. Canonical parents, operation state and each
    node's computation policy are preserved. Policies receive ``owner=self``
    when forwarding parent planning or preparation; custom policy hooks used in
    this mode must accept and forward that optional keyword.

    No ancestor projection graph is built. Only requested dependencies are
    planned. Conversion callbacks receive per-method source bindings so their
    late lookups use selected inputs and their fallback lookups retain this
    request owner without changing any canonical distribution's strategy.
    """

    def _plan_parent(
        self, distr: Distribution, parent: Distribution, state: str, **request: Any
    ) -> ComputationPlan:
        return distr.computation_policy.plan_parent(parent, state, owner=self, **request)

    def _prepare_parent(
        self, distr: Distribution, parent: Distribution, plan: ComputationPlan
    ) -> Any:
        return distr.computation_policy.prepare_parent(parent, plan, owner=self)

    def _conversion_distribution(
        self,
        distr: Distribution,
        method: ComputationMethodUnion,
        sources: Mapping[str, tuple[ComputationPlan, Method[Any, Any]]],
    ) -> Distribution:
        from pysatl_core.distributions._computation_inputs import bind_computation_inputs

        return bind_computation_inputs(distr, sources, owner=self)
