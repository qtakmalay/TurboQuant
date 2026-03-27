"""
Demo: verify TurboQuant distortion bounds from the paper.

Theoretical bounds (Theorem 1 & 2):
  MSE:  D_mse  <= sqrt(3)*pi/2 * 1/4^b  ≈ {1: 0.36, 2: 0.117, 3: 0.03, 4: 0.009}
  Prod: D_prod <= sqrt(3)*pi^2/d * ||y||^2/4^b
"""
import numpy as np
from turboquant import TurboQuantMSE, TurboQuantProd

SEED = 42
D = 1536        # same as paper's DBpedia/OpenAI3 experiments
N_SAMPLES = 500


def random_unit_vectors(n, d, rng):
    X = rng.standard_normal((n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X


def test_mse(bit_widths):
    print("=" * 60)
    print(f"TurboQuant_mse  |  d={D}, n_samples={N_SAMPLES}")
    print(f"{'b':>3}  {'D_mse (empirical)':>18}  {'D_mse (upper bound)':>20}")
    print("-" * 60)

    rng = np.random.default_rng(SEED + 1000)  # different seed from quantizer
    X = random_unit_vectors(N_SAMPLES, D, rng)

    theoretical = {1: 0.36, 2: 0.117, 3: 0.03, 4: 0.009}

    for b in bit_widths:
        tq = TurboQuantMSE(D, b, seed=SEED)
        mse_total = 0.0
        for i in range(N_SAMPLES):
            x_hat = tq.round_trip(X[i])
            mse_total += np.sum((X[i] - x_hat) ** 2)
        d_mse = mse_total / N_SAMPLES

        upper = theoretical.get(b, np.sqrt(3) * np.pi / 2 / 4**b)
        print(f"{b:>3}  {d_mse:>18.6f}  {upper:>20.6f}")


def test_inner_product(bit_widths):
    print()
    print("=" * 60)
    print(f"TurboQuant_prod  |  d={D}, n_samples={N_SAMPLES}")
    print(f"{'b':>3}  {'bias':>12}  {'D_prod (emp)':>14}  {'D_prod (upper)':>16}")
    print("-" * 60)

    rng = np.random.default_rng(SEED + 1000)  # different seed from quantizer
    X = random_unit_vectors(N_SAMPLES, D, rng)
    Y = random_unit_vectors(N_SAMPLES, D, rng)

    theoretical = {2: 1.57, 3: 0.56, 4: 0.18}

    for b in bit_widths:
        tq = TurboQuantProd(D, b, seed=SEED)

        errors = []
        biases = []
        for i in range(N_SAMPLES):
            x_hat = tq.round_trip(X[i])
            true_ip = Y[i] @ X[i]
            est_ip = Y[i] @ x_hat
            biases.append(est_ip - true_ip)
            errors.append((true_ip - est_ip) ** 2)

        avg_bias = np.mean(biases)
        d_prod = np.mean(errors)

        upper = theoretical.get(b, np.sqrt(3) * np.pi**2 / D / 4**b)
        upper_scaled = upper / D
        print(f"{b:>3}  {avg_bias:>12.6f}  {d_prod:>14.6f}  {upper_scaled:>16.6f}")


if __name__ == "__main__":
    bit_widths_mse = [1, 2, 3, 4]
    bit_widths_prod = [2, 3, 4]

    test_mse(bit_widths_mse)
    test_inner_product(bit_widths_prod)
