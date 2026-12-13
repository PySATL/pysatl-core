import numpy as np
import pytest
from scipy.stats import beta as scipy_beta

from pysatl_core.families.configuration import configure_families_register
from pysatl_core.types import CharacteristicName, FamilyName


def test_beta_available_from_default_registry():
    family = configure_families_register().get(FamilyName.BETA)
    dist = family(alpha=2.0, beta=3.0)

    assert dist.query_method(CharacteristicName.MEAN)() == pytest.approx(0.4)


@pytest.fixture
def beta_family():
    return configure_families_register().get(FamilyName.BETA)


@pytest.fixture
def beta_2_3(beta_family):
    return beta_family(alpha=2.0, beta=3.0)


@pytest.mark.parametrize(
    "alpha, beta, characteristic, expected",
    [
        (2.0, 3.0, CharacteristicName.VAR, 0.04),
        (0.5, 0.5, CharacteristicName.MEAN, 0.5),
        (0.5, 0.5, CharacteristicName.VAR, 0.125),
    ],
)
def test_beta_moments(beta_family, alpha, beta, characteristic, expected):
    dist = beta_family(alpha=alpha, beta=beta)
    assert dist.query_method(characteristic)() == pytest.approx(expected)


@pytest.mark.parametrize(
    "characteristic, reference",
    [
        (CharacteristicName.PDF, scipy_beta.pdf),
        (CharacteristicName.LPDF, scipy_beta.logpdf),
        (CharacteristicName.CDF, scipy_beta.cdf),
        (CharacteristicName.PPF, scipy_beta.ppf),
    ],
)
def test_beta_characteristic_matches_scipy_on_interior_array(beta_2_3, characteristic, reference):
    points = np.array([0.01, 0.2, 0.5, 0.8, 0.99])
    actual = beta_2_3.query_method(characteristic)(points)
    np.testing.assert_allclose(actual, reference(points, a=2.0, b=3.0))


@pytest.mark.parametrize(
    "characteristic, expected",
    [
        (CharacteristicName.PDF, [0.0, 0.0]),
        (CharacteristicName.LPDF, [-np.inf, -np.inf]),
        (CharacteristicName.CDF, [0.0, 1.0]),
    ],
)
def test_beta_characteristic_outside_support(beta_2_3, characteristic, expected):
    actual = beta_2_3.query_method(characteristic)(np.array([-0.1, 1.1]))
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    "alpha, beta, x, expected_pdf, expected_lpdf",
    [
        (2.0, 3.0, 0.0, 0.0, -np.inf),
        (1.0, 3.0, 0.0, 3.0, np.log(3.0)),
        (0.5, 3.0, 0.0, np.inf, np.inf),
        (3.0, 2.0, 1.0, 0.0, -np.inf),
        (3.0, 1.0, 1.0, 3.0, np.log(3.0)),
        (3.0, 0.5, 1.0, np.inf, np.inf),
    ],
)
def test_beta_pdf_and_lpdf_at_endpoints(beta_family, alpha, beta, x, expected_pdf, expected_lpdf):
    dist = beta_family(alpha=alpha, beta=beta)
    assert dist.query_method(CharacteristicName.PDF)(x) == pytest.approx(expected_pdf)
    assert dist.query_method(CharacteristicName.LPDF)(x) == pytest.approx(expected_lpdf)


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_beta_ppf_returns_support_endpoints(beta_2_3, p):
    assert beta_2_3.query_method(CharacteristicName.PPF)(p) == pytest.approx(p)


def test_beta_cdf_of_quantiles_recovers_probabilities(beta_2_3):
    probabilities = np.array([0.01, 0.25, 0.5, 0.75, 0.99])
    quantiles = beta_2_3.query_method(CharacteristicName.PPF)(probabilities)
    cdf = beta_2_3.query_method(CharacteristicName.CDF)
    np.testing.assert_allclose(cdf(quantiles), probabilities)


@pytest.mark.parametrize("p", [-0.1, 1.1])
def test_beta_ppf_rejects_probability_outside_unit_interval(beta_2_3, p):
    ppf = beta_2_3.query_method(CharacteristicName.PPF)
    with pytest.raises(ValueError):
        ppf(p)


def test_beta_support_is_closed_unit_interval(beta_2_3):
    points = np.array([-0.1, 0.0, 0.5, 1.0, 1.1])
    contains = beta_2_3.support.contains(points)
    np.testing.assert_array_equal(contains, [False, True, True, True, False])


@pytest.mark.parametrize("parameter", ["alpha", "beta"])
@pytest.mark.parametrize("invalid_value", [0.0, -1.0, np.nan, np.inf])
def test_beta_rejects_invalid_shape_parameter(beta_family, parameter, invalid_value):
    shapes = {"alpha": 2.0, "beta": 3.0}
    shapes[parameter] = invalid_value
    with pytest.raises(ValueError):
        beta_family(**shapes)
