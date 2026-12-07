"""Polymorphic descriptions of selected entry and conversion computations.

Construct ``EntryComputationPlan`` or ``ConversionComputationPlan`` directly;
``ComputationPlan`` is their abstract read interface. Existing imports of
``ComputationPlan``, ``ComputationStep`` and ``ParentComputationPlan`` from
``strategies`` remain available.
"""

from __future__ import annotations

__author__ = "Leonid Elkin, Mikhail Mikhailov, Irina Sergeeva"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from pysatl_core.distributions.computations.options import (
    EdgeOptionsDescriptor,
    ResolvedEdgeOptions,
)

if TYPE_CHECKING:
    from collections.abc import Hashable

    from pysatl_core.types import GenericCharacteristicName, LabelName


@dataclass(frozen=True, slots=True)
class ComputationStep:
    """
    One step of a strategy's execution plan for a target characteristic.

    Attributes
    ----------
    target : GenericCharacteristicName
        Characteristic produced by this step.
    sources : tuple[GenericCharacteristicName, ...]
        Characteristics consumed by this step.
    edge_kind : str
        Underlying edge kind: ``"entry_loop"`` or ``"computation"``.
    method_name : str
        Human-readable identifier of the underlying method (descriptor
        ``name`` when available, otherwise ``target``).
    options_descriptor : EdgeOptionsDescriptor
        Compact descriptor describing which user-supplied options will
        be consumed at this step.  Empty for self-loop steps.
    """

    target: GenericCharacteristicName
    sources: tuple[GenericCharacteristicName, ...]
    edge_kind: str
    method_name: str
    options_descriptor: EdgeOptionsDescriptor = field(default_factory=EdgeOptionsDescriptor)


@dataclass(frozen=True, slots=True)
class ComputationPlan(ABC):
    """Common read interface and option helpers for a selected computation.

    Strategies choose and prepare plans. Concrete plans describe either one
    entry method or a conversion path; neither performs computation itself.
    """

    target: GenericCharacteristicName
    domain: tuple[float, float] | None = field(default=None, kw_only=True)
    _cache_key: Hashable | None = field(default=None, repr=False, compare=False, kw_only=True)

    @property
    @abstractmethod
    def source(self) -> GenericCharacteristicName:
        """Starting characteristic selected for this plan."""
        ...

    @property
    @abstractmethod
    def steps(self) -> tuple[ComputationStep, ...]:
        """Ordered steps for this plan's own distribution."""
        ...

    @property
    def variant_name(self) -> LabelName | None:
        return None

    @property
    def mode(self) -> Literal["evaluate", "fit"]:
        return "evaluate"

    @property
    def dependencies(self) -> tuple[ParentComputationPlan, ...]:
        """Direct parent dependencies; conversion inputs have their own plans."""
        return ()

    @property
    def source_plan(self) -> ComputationPlan | None:
        return None

    @property
    def source_plans(self) -> tuple[ComputationPlan, ...]:
        return ()

    def required_options(self) -> tuple[str, ...]:
        """
        Return the names of all options that may be consumed by the plan.

        Useful for users that want to know which keyword arguments are
        meaningful for a particular ``query_method`` / ``calculate_characteristic``
        call.
        """
        seen: dict[str, None] = {}
        for step in self.steps:
            for opt in step.options_descriptor.options:
                seen.setdefault(opt.name, None)
        return tuple(seen)

    def required_characteristic_options(self) -> tuple[str, ...]:
        """
        Return the names of all *characteristic* options across all steps.

        These are the options that are intrinsic to the characteristic and
        should be broadcast to every step that declares them.  They also
        affect the cache key.
        """
        seen: dict[str, None] = {}
        for step in self.steps:
            for opt in step.options_descriptor.characteristic_options:
                seen.setdefault(opt.name, None)
        return tuple(seen)

    def required_computation_options(self) -> tuple[str, ...]:
        """
        Return the names of all *computation* options across all steps.

        These are fitter-specific options that control numerical algorithms.
        Both option kinds affect the preparation cache key.
        """
        seen: dict[str, None] = {}
        for step in self.steps:
            for opt in step.options_descriptor.computation_options:
                seen.setdefault(opt.name, None)
        return tuple(seen)

    def with_options(self, step_index: int, **kwargs: Any) -> dict[int, ResolvedEdgeOptions]:
        """
        Create a :data:`StepOptions` mapping with validated options for one step.

        This is the recommended way to build the ``options`` parameter for
        :meth:`ComputationStrategy.query_method`.  Call it once per step
        that needs non-default options and merge the results::

            plan = distr.explain_computation_path("ppf")
            opts = plan.with_options(0, tol=0.1) | plan.with_options(1, eps=1e-3)
            ppf = distr.query_method("ppf", options=opts)

        Option values are validated eagerly (type-cast + predicate check)
        so errors surface here rather than deep inside the strategy.

        Parameters
        ----------
        step_index : int
            0-based index into :attr:`steps`.
        **kwargs : Any
            Option values for that step.

        Returns
        -------
        dict[int, ResolvedEdgeOptions]
            A single-entry :data:`StepOptions` mapping that can be
            merged with other such mappings via ``|``.

        Raises
        ------
        IndexError
            If ``step_index`` is out of range.
        TypeError
            If a value cannot be cast to the declared type.
        ValueError
            If a value fails the option's validation predicate.
        """
        if step_index < 0 or step_index >= len(self.steps):
            raise IndexError(
                f"step_index {step_index} out of range for plan with {len(self.steps)} steps."
            )
        resolved = self.steps[step_index].options_descriptor.with_values(**kwargs)
        return {step_index: resolved}


@dataclass(frozen=True, slots=True)
class EntryComputationPlan(ComputationPlan):
    """One named entry method, with dependencies selected by parent strategies."""

    step: ComputationStep
    variant_name: LabelName | None = None
    mode: Literal["evaluate", "fit"] = "evaluate"
    dependencies: tuple[ParentComputationPlan, ...] = ()

    def __post_init__(self) -> None:
        if (
            self.step.edge_kind != "entry_loop"
            or self.step.target != self.target
            or self.step.sources != (self.target,)
        ):
            raise ValueError("An entry plan must contain a self-loop for its target.")
        if self.mode not in {"evaluate", "fit"}:
            raise ValueError("Entry mode must be 'evaluate' or 'fit'.")

    @property
    def source(self) -> GenericCharacteristicName:
        return self.target

    @property
    def steps(self) -> tuple[ComputationStep, ...]:
        return (self.step,)


@dataclass(frozen=True, slots=True)
class ConversionComputationPlan(ComputationPlan):
    """A conversion path with its selected input plans on the same distribution.

    The primary source identifies the chosen route. Variant and mode are read
    from that source plan, so they cannot disagree with the selected input.
    """

    source: GenericCharacteristicName = field()
    steps: tuple[ComputationStep, ...] = field()
    source_plans: tuple[ComputationPlan, ...] = field()

    def __post_init__(self) -> None:
        if not self.steps or self.steps[-1].target != self.target:
            raise ValueError("A conversion path must end at its plan's target.")
        targets = {plan.target for plan in self.source_plans}
        if len(targets) != len(self.source_plans) or self.source not in targets:
            raise ValueError("Conversion inputs must have distinct targets and include the source.")
        if self.source not in self.steps[0].sources:
            raise ValueError("The first conversion step must use the primary source.")
        for step in self.steps:
            if step.edge_kind != "computation" or not set(step.sources) <= targets:
                raise ValueError("Conversion steps must use available input characteristics.")
            targets.add(step.target)

    @property
    def source_plan(self) -> ComputationPlan:
        return next(plan for plan in self.source_plans if plan.target == self.source)

    @property
    def variant_name(self) -> LabelName | None:
        return self.source_plan.variant_name

    @property
    def mode(self) -> Literal["evaluate", "fit"]:
        return self.source_plan.mode


@dataclass(frozen=True, slots=True)
class ParentComputationPlan:
    """One role/characteristic dependency selected by its parent's strategy."""

    role: str
    characteristic: str
    domain: tuple[float, float] | None
    plan: ComputationPlan
