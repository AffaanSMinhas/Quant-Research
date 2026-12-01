"""PCA: the spectral theorem's guarantees, checked on real covariance matrices."""

import numpy as np
import pytest

from src.pca import pca, pca_of_returns


@pytest.fixture
def cov(mixed_returns):
    return mixed_returns.cov()


def test_eigenvalues_are_non_negative_and_descending(cov):
    res = pca(cov)
    assert (res.eigenvalues >= 0).all()
    assert np.all(np.diff(res.eigenvalues) <= 1e-15)


def test_eigenvectors_are_orthonormal(cov):
    V = pca(cov).eigenvectors
    assert np.allclose(V.T @ V, np.eye(V.shape[0]), atol=1e-10)


def test_decomposition_rebuilds_the_matrix(cov):
    res = pca(cov)
    assert np.allclose(res.eigenvectors @ np.diag(res.eigenvalues) @ res.eigenvectors.T, cov.values, atol=1e-12)


def test_explained_variance_sums_to_one(cov):
    assert np.isclose(pca(cov).explained_variance_ratio.sum(), 1.0)


def test_components_needed_for_a_threshold(cov):
    res = pca(cov)
    k = res.n_components_for(0.9)
    cum = np.cumsum(res.explained_variance_ratio)
    assert cum[k - 1] >= 0.9 and (k == 1 or cum[k - 2] < 0.9)


def test_covariance_pca_is_dominated_by_the_most_volatile_asset(mixed_returns):
    """The asset with 4x the volatility of the calmest dominates PC1 of the covariance
    matrix, but not of the correlation matrix."""
    cov_pc1 = np.abs(pca_of_returns(mixed_returns, "covariance").eigenvectors[:, 0])
    corr_pc1 = np.abs(pca_of_returns(mixed_returns, "correlation").eigenvectors[:, 0])
    assert cov_pc1.argmax() == 0 and cov_pc1[0] > 0.9
    assert corr_pc1.max() < 0.8


def test_unknown_matrix_type_is_rejected(mixed_returns):
    with pytest.raises(ValueError):
        pca_of_returns(mixed_returns, "returns")
