"""Error metrics per region.

Fixed v1 metric set with documented edge-case policies: ``abs_error``,
``inf_norm`` (the zero-reference policy substitutes the absolute error for
the relative one), ``lre`` (capped at 16.0), and the ppf metrics ``e1`` /
``e2_true``.  Diagnostics (``e2_self_consistency`` and the unanswered
counts) carry numbers that are *not* accuracy against the reference;
partial reference coverage is still a measurement, with holes counted and
enumerated in the excluded-points dictionary.
"""

from __future__ import annotations

__author__ = "Fedor Myznikov"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from pysatl_core.types import CharacteristicName
from pysatl_core_bench.accuracy.dto import (
    EXCLUSION_INVALID_SUBJECT,
    EXCLUSION_MISSING_REFERENCE,
    EXCLUSION_SINGULARITY,
    ExcludedPoint,
    MetricRecord,
)
from pysatl_core_bench.accuracy.errors import FrameworkDefect
from pysatl_core_bench.accuracy.scenarios.grid import Grid
from pysatl_core_bench.accuracy.scenarios.spec import AccuracyQuery
from pysatl_core_bench.accuracy.types import PROBABILITY_SCALE

Float64Array = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

__all__ = ["MetricsEvaluator", "LRE_CAP"]

CdfFollowup = Callable[[Float64Array], Float64Array]
"""Quantile follow-up: CDF of one side evaluated at the found quantiles."""

LRE_CAP = 16.0


class MetricsEvaluator:
    """Computes error metrics of one pair over one region grid."""

    def evaluate(
        self,
        *,
        query: AccuracyQuery,
        grid: Grid,
        subject_values: Float64Array,
        reference_values: Float64Array,
        missing_reference: BoolArray | None = None,
        excluded: BoolArray | None = None,
        subject_cdf_followup: CdfFollowup | None = None,
        reference_cdf_followup: CdfFollowup | None = None,
    ) -> MetricRecord:
        """Build the :class:`MetricRecord` for one (query, region) cell.

        ``missing_reference`` masks points the reference does not cover;
        ``excluded`` masks points excluded by special-point policies.
        ``subject_cdf_followup`` computes the subject CDF and enables the
        ``e2_self_consistency`` diagnostic; ``reference_cdf_followup``
        computes the reference CDF and enables the ``e2_true`` accuracy
        metric (both ppf scenarios only).
        """
        y = np.asarray(subject_values, dtype=np.float64).ravel()
        y_true = np.asarray(reference_values, dtype=np.float64).ravel()
        if y.size != grid.points.size or y_true.size != grid.points.size:
            # The values are grid-bound by pipeline contract (a source
            # answers per point of the grid it was handed); a misaligned
            # array cannot be attributed to coordinates, so the
            # dictionary would be fiction.  Sources returning wrong-length
            # arrays are a framework defect, not a measurement outcome.
            msg = (
                "metric evaluation contract violated: subject/reference value arrays "
                f"must align with the grid points ({y.size} / {y_true.size} values "
                f"for {grid.points.size} points)"
            )
            raise FrameworkDefect(msg)
        missing = (
            np.zeros(y.shape, dtype=bool)
            if missing_reference is None
            else np.asarray(missing_reference, dtype=bool).ravel()
        )
        excluded = (
            np.zeros(y.shape, dtype=bool)
            if excluded is None
            else np.asarray(excluded, dtype=bool).ravel()
        )
        with np.errstate(invalid="ignore"):
            bad = ~np.isfinite(y) | ~np.isfinite(y_true)
        compared = ~(missing | excluded | bad)
        # Reference non-finiteness is already counted by the missing mask;
        # the non-finite *subject* values would otherwise vanish silently:
        # they get their own counter.
        subject_invalid = ~np.isfinite(y) & ~missing & ~excluded
        n_invalid_subject = int(subject_invalid.sum())

        record = MetricRecord(
            characteristic=str(query.characteristic),
            output_scale=grid.region.output_scale,
            region=grid.region.name,
            grid_hash=grid.grid_hash,
            n_missing_reference=int(missing.sum()),
            n_excluded=int(excluded.sum()),
            n_compared=int(compared.sum()),
            n_invalid_subject=n_invalid_subject,
            excluded_points=self._excluded_points(grid.points, missing, excluded, subject_invalid),
        )
        if not compared.any():
            return record

        diff = np.abs(y[compared] - y_true[compared])
        ref = np.abs(y_true[compared])
        denominator = np.where(ref != 0.0, ref, 1.0)
        relative = diff / denominator

        metrics: dict[str, float] = {
            "abs_error": float(diff.max()),
            "inf_norm": float(relative.max()),
        }
        # the 16-digit cap applies to any inf_norm below 1e-16,
        # not only to the exact zero.
        metrics["lre"] = (
            LRE_CAP if metrics["inf_norm"] < 10.0**-LRE_CAP else -math.log10(metrics["inf_norm"])
        )
        diagnostics: dict[str, float] = {}
        if query.characteristic == CharacteristicName.PPF:
            metrics["e1"] = float((diff / np.maximum(ref, 1.0)).max())
            self._fill_ppf_followups(
                metrics,
                diagnostics,
                grid,
                y,
                compared,
                subject_cdf_followup,
                reference_cdf_followup,
            )
        if diagnostics:
            record = replace(record, metrics=metrics, diagnostics=diagnostics)
        else:
            record = replace(record, metrics=metrics)
        return record

    @staticmethod
    def _excluded_points(
        points: Float64Array,
        missing: BoolArray,
        excluded: BoolArray,
        subject_invalid: BoolArray,
    ) -> tuple[ExcludedPoint, ...]:
        """excluded-points dictionary of one cell: coordinate + reason tag per point.

        Only *inside-support* points land here (the grid never carries
        out-of-support points); the reason tag is the name of the counter
        that aggregates the same fact, so the dictionary and the counters
        cannot drift apart.  A point both missing at the reference and
        invalid at the subject is tagged ``n_missing_reference`` — the
        reference hole explains the non-comparison on its own.
        """
        entries: list[ExcludedPoint] = []
        for x, miss, excl, invalid in zip(points, missing, excluded, subject_invalid, strict=True):
            if miss:
                entries.append(ExcludedPoint(float(x), EXCLUSION_MISSING_REFERENCE))
            elif excl:
                entries.append(ExcludedPoint(float(x), EXCLUSION_SINGULARITY))
            elif invalid:
                entries.append(ExcludedPoint(float(x), EXCLUSION_INVALID_SUBJECT))
        return tuple(entries)

    def _fill_ppf_followups(
        self,
        metrics: dict[str, float],
        diagnostics: dict[str, float],
        grid: Grid,
        subject_quantiles: Float64Array,
        compared: BoolArray,
        subject_cdf_followup: CdfFollowup | None,
        reference_cdf_followup: CdfFollowup | None,
    ) -> None:
        """Fill ``e2_true`` and the ``e2_self_consistency`` diagnostic.

        Both follow-ups make sense only on probability levels (the levels
        axis of a ppf grid *is* the probability axis); a follow-up that
        answers non-finitely at some compared point is excluded from its
        maximum and counted — silence and NaN are both dishonest.
        """
        if grid.region.output_scale != PROBABILITY_SCALE:
            return
        levels = np.asarray(grid.points, dtype=np.float64).ravel()
        if subject_cdf_followup is not None:
            gap, unanswered = self._followup_max_gap(
                subject_cdf_followup, subject_quantiles, levels, compared
            )
            if gap is not None:
                diagnostics["e2_self_consistency"] = gap
            if unanswered:
                diagnostics["e2_self_consistency_unanswered"] = float(unanswered)
        if reference_cdf_followup is not None:
            gap, unanswered = self._followup_max_gap(
                reference_cdf_followup, subject_quantiles, levels, compared
            )
            if gap is not None:
                metrics["e2_true"] = gap
            if unanswered:
                diagnostics["e2_true_unanswered"] = float(unanswered)

    @staticmethod
    def _followup_max_gap(
        followup: CdfFollowup,
        subject_quantiles: Float64Array,
        levels: Float64Array,
        compared: BoolArray,
    ) -> tuple[float | None, int]:
        """``max |F(q_found) - p|`` over compared levels with finite answers.

        Returns the maximum and the count of compared points where the
        follow-up did not answer finitely (excluded from the maximum).
        """
        f_of_q = np.asarray(followup(subject_quantiles), dtype=np.float64).ravel()
        with np.errstate(invalid="ignore"):
            gap = np.abs(f_of_q[compared] - levels[compared])
        finite = np.isfinite(gap)
        value = float(gap[finite].max()) if finite.any() else None
        return value, int((~finite).sum())
