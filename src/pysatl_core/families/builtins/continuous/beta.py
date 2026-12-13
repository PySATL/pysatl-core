from __future__ import annotations

from math import isfinite, log
from typing import cast

import numpy as np
from scipy.special import betainc, betaincinv, betaln, xlog1py, xlogy

from pysatl_core.distributions.support import ContinuousSupport
from pysatl_core.families.parametric_family import ParametricFamily
from pysatl_core.families.parametrizations import Parametrization, constraint, parametrization
from pysatl_core.families.registry import ParametricFamilyRegister
from pysatl_core.types import CharacteristicName, FamilyName, NumericArray, UnivariateContinuous


def configure_beta_family() -> None:
    """Configure and register the standard Beta distribution family on [0, 1]."""
    if ParametricFamilyRegister.contains(FamilyName.BETA):
        return

    def _scaled_shapes(parameters: Parametrization) -> tuple[float, float, float]:
        """Scale both shapes by the same factor so their sum cannot overflow."""
        parameters = cast(_AlphaBeta, parameters)
        scale = max(1.0, parameters.alpha, parameters.beta)
        return parameters.alpha / scale, parameters.beta / scale, scale

    def mean_func(parameters: Parametrization) -> float:
        alpha, beta, _ = _scaled_shapes(parameters)
        return alpha / (alpha + beta)

    def var_func(parameters: Parametrization) -> float:
        alpha, beta, scale = _scaled_shapes(parameters)
        total = alpha + beta
        return (alpha / total) * (beta / total) / (total + 1.0 / scale) / scale

    def _endpoint_lpdf(shape: float, other_shape: float) -> float:
        if shape == 1.0:
            return log(other_shape)
        return np.inf if shape < 1.0 else -np.inf

    def lpdf(parameters: Parametrization, x: NumericArray) -> NumericArray:
        parameters = cast(_AlphaBeta, parameters)
        alpha, beta = parameters.alpha, parameters.beta
        x_arr = np.asarray(x, dtype=np.float64)
        result = np.full_like(x_arr, -np.inf)
        interior = (x_arr > 0.0) & (x_arr < 1.0)
        values = x_arr[interior]
        result[interior] = (
            xlogy(alpha - 1.0, values) + xlog1py(beta - 1.0, -values) - betaln(alpha, beta)
        )
        result[x_arr == 0.0] = _endpoint_lpdf(alpha, beta)
        result[x_arr == 1.0] = _endpoint_lpdf(beta, alpha)
        result[np.isnan(x_arr)] = np.nan
        return result

    def pdf(parameters: Parametrization, x: NumericArray) -> NumericArray:
        return cast(NumericArray, np.exp(lpdf(parameters, x)))

    def cdf(parameters: Parametrization, x: NumericArray) -> NumericArray:
        parameters = cast(_AlphaBeta, parameters)
        x_arr = np.asarray(x, dtype=np.float64)
        return cast(NumericArray, betainc(parameters.alpha, parameters.beta, np.clip(x_arr, 0, 1)))

    def ppf(parameters: Parametrization, p: NumericArray) -> NumericArray:
        parameters = cast(_AlphaBeta, parameters)
        p_arr = np.asarray(p, dtype=np.float64)
        if np.any((p_arr < 0.0) | (p_arr > 1.0)):
            raise ValueError("Probability must be in [0, 1]")
        return cast(NumericArray, betaincinv(parameters.alpha, parameters.beta, p_arr))

    def _support(_: Parametrization) -> ContinuousSupport:
        return ContinuousSupport(left=0.0, right=1.0)

    beta_family = ParametricFamily(
        name=FamilyName.BETA,
        distr_type=UnivariateContinuous,
        distr_parametrizations=["alphaBeta"],
        distr_characteristics={
            CharacteristicName.MEAN: mean_func,
            CharacteristicName.VAR: var_func,
            CharacteristicName.LPDF: lpdf,
            CharacteristicName.PDF: pdf,
            CharacteristicName.CDF: cdf,
            CharacteristicName.PPF: ppf,
        },
        support_by_parametrization=_support,
    )

    @parametrization(family=beta_family, name="alphaBeta")
    class _AlphaBeta(Parametrization):
        alpha: float
        beta: float

        @constraint(description="alpha > 0 and finite")
        def check_alpha(self) -> bool:
            return isfinite(self.alpha) and self.alpha > 0

        @constraint(description="beta > 0 and finite")
        def check_beta(self) -> bool:
            return isfinite(self.beta) and self.beta > 0

    ParametricFamilyRegister.register(beta_family)
