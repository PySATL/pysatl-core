"""Deferred entry adapters and structural specification validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Any
from weakref import ref

from pysatl_core.distributions.computations.computation import AnalyticalComputation
from pysatl_core.distributions.registry import characteristic_registry
from pysatl_core.types import TransformationMethodSpec, TransformationMethodSpecsMap


def structurally_reachable(base: Any, target: str) -> bool:
    """Check graph reachability without consulting or preparing a strategy."""
    if target in base.entry_computations:
        return True
    registry = characteristic_registry()
    if target not in registry.declared_characteristics:
        return False
    view = registry.view(base)
    reachable = set(base.entry_computations)
    while True:
        additions = set()
        for source in reachable:
            for destination in view.successors(source):
                for edge in view.variants(source, destination).values():
                    sources = getattr(edge.method, "sources", (source,))
                    if all(s in reachable for s in sources):
                        additions.add(destination)
        expanded = reachable | additions
        if expanded == reachable:
            return target in reachable
        reachable = expanded


def normalize_specs(
    methods: TransformationMethodSpecsMap, state: Any, bases: Mapping[str, Any]
) -> Mapping[str, Mapping[str, TransformationMethodSpec[Any, Any]]]:
    """Freeze available variants; requirements/factory pairs mean evaluate."""
    normalized = {}
    for target, variants in methods.items():
        if not variants:
            raise ValueError(f"Characteristic '{target}' must provide at least one variant.")
        available = {}
        for name, raw in variants.items():
            spec = (
                raw if isinstance(raw, TransformationMethodSpec) else TransformationMethodSpec(*raw)
            )
            if spec.target is not None and spec.target != target:
                raise ValueError("Specification target does not match its mapping key.")
            if spec.variant_name is not None and spec.variant_name != name:
                raise ValueError("Specification variant name does not match its mapping key.")
            required = (
                spec.source_requirements(state)
                if callable(spec.source_requirements)
                else spec.source_requirements
            )
            unknown = set(required) - set(bases)
            if unknown:
                raise ValueError(f"Unknown parent roles: {sorted(unknown)}")
            if not all(
                structurally_reachable(bases[role], characteristic)
                for role, characteristics in required.items()
                for characteristic in characteristics
            ):
                continue
            available[name] = replace(
                spec,
                target=target,
                variant_name=name,
                source_requirements=MappingProxyType(
                    {role: tuple(chars) for role, chars in required.items()}
                ),
            )
        if available:
            normalized[target] = MappingProxyType(available)
    return MappingProxyType(normalized)


class TransformationMethod[In, Out](AnalyticalComputation[In, Out]):
    """Named entry adapter; construction does not resolve parents or call a factory.

    Canonical adapters refer weakly to their owner. Temporary execution views
    retain their owner so captured adapters remain usable after preparation.
    """

    __slots__ = ("spec", "transformation", "source_requirements")

    spec: TransformationMethodSpec[In, Out]
    transformation: Any
    source_requirements: Any

    def __init__(
        self,
        *,
        spec: TransformationMethodSpec[In, Out],
        owner: Any,
        transformation: Any = None,
        keep_owner_alive: bool = False,
    ) -> None:
        owner_ref = (lambda: owner) if keep_owner_alive else ref(owner)

        def deferred(*args: Any, **options: Any) -> Any:
            distribution = owner_ref()
            if distribution is None:
                raise RuntimeError("The entry adapter's distribution has been released.")
            domain = options.pop("domain", None)
            request = {
                key: options.pop(key)
                for key in ("options", "characteristic_options", "computation_defaults")
                if key in options
            }
            method = distribution.query_method(
                spec.target, domain=domain, variant_name=spec.variant_name, **request
            )
            return method(*args, **options)

        object.__setattr__(self, "target", spec.target)
        object.__setattr__(self, "func", deferred)
        object.__setattr__(self, "spec", spec)
        object.__setattr__(self, "transformation", transformation)
        object.__setattr__(self, "source_requirements", spec.source_requirements)


def rebind_entry_computations(
    entries: Mapping[str, Mapping[str, AnalyticalComputation[Any, Any]]],
    owner: Any,
    *,
    keep_owner_alive: bool = False,
) -> MappingProxyType[str, MappingProxyType[str, AnalyticalComputation[Any, Any]]]:
    """Retain ready methods and bind deferred entry adapters to a copied owner."""
    return MappingProxyType(
        {
            target: MappingProxyType(
                {
                    name: TransformationMethod(
                        spec=method.spec,
                        owner=owner,
                        transformation=method.transformation,
                        keep_owner_alive=keep_owner_alive,
                    )
                    if isinstance(method, TransformationMethod)
                    else method
                    for name, method in variants.items()
                }
            )
            for target, variants in entries.items()
        }
    )


__all__ = ["TransformationMethod"]
