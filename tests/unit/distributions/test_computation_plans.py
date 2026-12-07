"""Public plan invariants and polymorphic option handling."""

from __future__ import annotations

from dataclasses import dataclass, replace

import pytest

from pysatl_core.distributions.computations.options import (
    ComputationOption,
    EdgeOptionsDescriptor,
)
from pysatl_core.distributions.plans import (
    ComputationPlan,
    ComputationStep,
    ConversionComputationPlan,
    EntryComputationPlan,
)


def entry(target: str, variant: str = "evaluate") -> EntryComputationPlan:
    return EntryComputationPlan(
        target,
        ComputationStep(target, (target,), "entry_loop", variant),
        variant_name=variant,
        mode="fit" if variant == "fit" else "evaluate",
    )


@pytest.mark.parametrize(
    "step",
    [
        ComputationStep("B", ("A",), "entry_loop", "evaluate"),
        ComputationStep("A", ("B",), "entry_loop", "evaluate"),
        ComputationStep("A", ("A",), "computation", "evaluate"),
    ],
)
def test_entry_plan_rejects_a_step_for_another_computation(step: ComputationStep) -> None:
    with pytest.raises(ValueError, match="self-loop"):
        EntryComputationPlan("A", step)


@pytest.mark.parametrize("inputs", [(), (entry("B"),), (entry("A"), entry("A"))])
def test_conversion_requires_an_unambiguous_primary_input(
    inputs: tuple[ComputationPlan, ...],
) -> None:
    with pytest.raises(ValueError, match="distinct targets and include the source"):
        ConversionComputationPlan(
            "C", "A", (ComputationStep("C", ("A",), "computation", "convert"),), inputs
        )


@pytest.mark.parametrize(
    "steps",
    [(), (ComputationStep("B", ("A",), "computation", "convert"),)],
)
def test_conversion_path_must_reach_its_target(steps: tuple[ComputationStep, ...]) -> None:
    with pytest.raises(ValueError, match="end at its plan's target"):
        ConversionComputationPlan("C", "A", steps, (entry("A"),))


def test_conversion_rejects_an_unavailable_hyperedge_input() -> None:
    with pytest.raises(ValueError, match="available input characteristics"):
        ConversionComputationPlan(
            "C",
            "A",
            (ComputationStep("C", ("A", "B"), "computation", "combine"),),
            (entry("A"),),
        )


def test_conversion_rejects_primary_metadata_from_an_unused_input() -> None:
    with pytest.raises(ValueError, match="first conversion step must use the primary source"):
        ConversionComputationPlan(
            "C",
            "A",
            (ComputationStep("C", ("B",), "computation", "convert"),),
            (entry("A", "fit"), entry("B")),
        )


def test_conversion_metadata_follows_the_primary_input_after_replacement() -> None:
    primary = entry("A", "fit")
    secondary = entry("B")
    plan = ConversionComputationPlan(
        "C",
        "A",
        (ComputationStep("C", ("A", "B"), "computation", "combine"),),
        (secondary, primary),
    )
    assert plan.source_plan is primary
    assert (plan.variant_name, plan.mode) == ("fit", "fit")
    changed = replace(plan, source_plans=(secondary, entry("A")))
    assert (changed.variant_name, changed.mode) == ("evaluate", "evaluate")
    assert plan.source_plan is primary
    assert (plan.variant_name, plan.mode) == ("fit", "fit")


def test_common_option_interface_supports_concrete_and_user_plan_types() -> None:
    descriptor = EdgeOptionsDescriptor(
        computation_options=(ComputationOption("precision", int, 5),)
    )
    step = ComputationStep("C", ("A",), "computation", "convert", descriptor)
    direct = EntryComputationPlan(
        "C", ComputationStep("C", ("C",), "entry_loop", "fit", descriptor), mode="fit"
    )
    converted = ConversionComputationPlan("C", "A", (step,), (entry("A"),))

    @dataclass(frozen=True, slots=True)
    class CustomPlan(ComputationPlan):
        @property
        def source(self) -> str:
            return "A"

        @property
        def steps(self) -> tuple[ComputationStep, ...]:
            return (step,)

    def configure(plan: ComputationPlan) -> int:
        assert plan.required_options() == ("precision",)
        assert plan.required_computation_options() == ("precision",)
        return int(plan.with_options(0, precision="9")[0].values["precision"])

    assert [configure(plan) for plan in (direct, converted, CustomPlan("C"))] == [9, 9, 9]
