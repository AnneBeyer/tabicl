import numpy as np
from numpy.testing import assert_allclose
from sklearn.preprocessing import PowerTransformer

from tabicl._sklearn.preprocessing import YeoJohnsonTransformer


def test_yeo_johnson_matches_power_transformer():
    """`YeoJohnsonTransformer` replaces scikit-learn's `PowerTransformer` in the
    preprocessing and must give the same exponents and transformed values."""
    rng = np.random.default_rng(0)
    X = np.expm1(rng.standard_normal((20, 5)))
    X_new = np.expm1(rng.standard_normal((20, 5)))

    expected = PowerTransformer().fit(X)
    transformer = YeoJohnsonTransformer().fit(X)

    assert_allclose(transformer.lambdas_, expected.lambdas_, atol=1e-6)
    assert_allclose(transformer.transform(X_new), expected.transform(X_new), atol=1e-6)
