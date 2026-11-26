"""Exception hierarchy of the accuracy benchmarking model.

Pipeline states (e.g. a rejected scenario) are exceptions — the run never
starts and the state is never reported as a result status; outcome statuses
are values of :class:`~pysatl_core_bench.accuracy.types.Status`, never
exceptions.  Exceptions escaping a source call are data/execution defects
mapped to a status by the runner: at *assess* time both a broken source and
an unservable configuration collapse into ``UNAVAILABLE`` readiness and the
per-role readiness map applies, at *prepare/evaluate* time a subject crash
is ``failed`` and a reference crash is ``invalid_reference``.  Genuine
framework bugs raise :class:`FrameworkDefect` and propagate.
"""

from __future__ import annotations

__author__ = "Fedor Myznikov"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


class BenchError(Exception):
    """Base class for all pysatl_core_bench errors."""


class ScenarioRejected(BenchError):
    """A scenario cannot be loaded: the run does not start.

    This is a pipeline state, *not* a result status.  Raised for unreadable
    configurations, unknown fields, or contradictory grammar.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class SourceNotRegistered(BenchError):
    """A scenario references a ``source_id`` absent from the registry."""


class SourceOperationError(BenchError):
    """A value source failed while producing values or metadata."""


class AdapterConfigurationError(BenchError):
    """A participant configuration is not supported by its adapter.

    Raised by adapters internally and translated into a
    ``Readiness.UNSUPPORTED_CONFIGURATION`` verdict; never a silent fallback.
    """


class GridMismatchError(BenchError):
    """Pairwise agreement requested over incomparable results.

    The operation is defined only for two results of the same scenario pair
    measured on the same grids; a differing ``grid_hash`` or a differing
    pair is an explicit error, never a silent comparison of quantities that
    are not comparable.
    """


class FrameworkDefect(BenchError):
    """An invariant of the framework itself was violated.

    Unlike a source failure this always indicates a bug in pysatl_core_bench
    (or a misuse of its API), so it propagates instead of becoming a status.
    """


__all__ = [
    "AdapterConfigurationError",
    "BenchError",
    "FrameworkDefect",
    "GridMismatchError",
    "ScenarioRejected",
    "SourceNotRegistered",
    "SourceOperationError",
]
