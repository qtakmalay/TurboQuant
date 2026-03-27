import numpy as np
from scipy.special import gammaln
from scipy.integrate import quad


def beta_pdf(x, d):
    """PDF of a coordinate of a uniformly random point on S^{d-1}.
    f_X(x) = Gamma(d/2) / (sqrt(pi) * Gamma((d-1)/2)) * (1 - x^2)^{(d-3)/2}
    for x in [-1, 1].
    """
    if abs(x) >= 1.0:
        return 0.0
    log_coeff = gammaln(d / 2) - 0.5 * np.log(np.pi) - gammaln((d - 1) / 2)
    return np.exp(log_coeff + ((d - 3) / 2) * np.log(1 - x * x))


def lloyd_max(d, b, max_iter=200, tol=1e-12):
    """Compute optimal scalar quantizer centroids for the Beta distribution
    using the Lloyd-Max (continuous 1D k-means) algorithm.

    Returns sorted array of 2^b centroids in [-1, 1].
    """
    n_centroids = 2 ** b
    # for large d, the Beta distribution concentrates around 0 with std ~ 1/sqrt(d)
    # initialize centroids using quantiles of the Gaussian approximation N(0, 1/d)
    # but keep boundaries at [-1, 1] for the Lloyd-Max integration
    from scipy.stats import norm
    sigma = 1.0 / np.sqrt(d)
    quantile_points = np.linspace(1 / (2 * n_centroids), 1 - 1 / (2 * n_centroids), n_centroids)
    centroids = norm.ppf(quantile_points, loc=0, scale=sigma)
    centroids = np.clip(centroids, -0.999, 0.999)

    for _ in range(max_iter):
        # boundaries = midpoints between consecutive centroids
        boundaries = np.concatenate([[-1.0],
                                     (centroids[:-1] + centroids[1:]) / 2,
                                     [1.0]])

        new_centroids = np.zeros(n_centroids)
        for i in range(n_centroids):
            lo, hi = boundaries[i], boundaries[i + 1]
            num, _ = quad(lambda x: x * beta_pdf(x, d), lo, hi)
            den, _ = quad(lambda x: beta_pdf(x, d), lo, hi)
            if den > 1e-30:
                new_centroids[i] = num / den
            else:
                new_centroids[i] = (lo + hi) / 2

        if np.max(np.abs(new_centroids - centroids)) < tol:
            break
        centroids = new_centroids

    return centroids


class TurboQuantMSE:
    """Algorithm 1: TurboQuant optimized for MSE."""

    def __init__(self, d, b, seed=None):
        self.d = d
        self.b = b
        self.rng = np.random.default_rng(seed)

        # random rotation via QR of Gaussian matrix
        G = self.rng.standard_normal((d, d))
        Q, R = np.linalg.qr(G)
        # ensure uniform Haar rotation
        Q = Q @ np.diag(np.sign(np.diag(R)))
        self.Pi = Q

        # precompute codebook
        self.centroids = lloyd_max(d, b)

    def quantize(self, x):
        """Quant_mse(x) -> idx (array of b-bit integers)."""
        y = self.Pi @ x
        # nearest centroid per coordinate
        dists = np.abs(y[:, None] - self.centroids[None, :])
        idx = np.argmin(dists, axis=1).astype(np.int32)
        return idx

    def dequantize(self, idx):
        """DeQuant_mse(idx) -> reconstructed x̃."""
        y_tilde = self.centroids[idx]
        x_tilde = self.Pi.T @ y_tilde
        return x_tilde

    def round_trip(self, x):
        """Quantize then dequantize."""
        return self.dequantize(self.quantize(x))


class TurboQuantProd:
    """Algorithm 2: TurboQuant optimized for inner product (unbiased)."""

    def __init__(self, d, b, seed=None):
        assert b >= 2, "Inner product TurboQuant needs b >= 2 (uses b-1 bits for MSE + 1 bit QJL)"
        self.d = d
        self.b = b
        rng = np.random.default_rng(seed)

        # MSE quantizer with b-1 bits
        self.mse_quant = TurboQuantMSE(d, b - 1, seed=rng.integers(2**31))

        # random projection matrix for QJL
        self.S = rng.standard_normal((d, d))

    def quantize(self, x):
        """Quant_prod(x) -> (idx, qjl, gamma)."""
        idx = self.mse_quant.quantize(x)
        x_hat = self.mse_quant.dequantize(idx)
        r = x - x_hat                      # residual
        qjl = np.sign(self.S @ r)          # 1-bit QJL
        gamma = np.linalg.norm(r)           # ||r||_2
        return idx, qjl, gamma

    def dequantize(self, idx, qjl, gamma):
        """DeQuant_prod(idx, qjl, gamma) -> reconstructed x̃."""
        x_mse = self.mse_quant.dequantize(idx)
        x_qjl = np.sqrt(np.pi / 2) / self.d * gamma * (self.S.T @ qjl)
        return x_mse + x_qjl

    def round_trip(self, x):
        """Quantize then dequantize."""
        idx, qjl, gamma = self.quantize(x)
        return self.dequantize(idx, qjl, gamma)
