# TurboQuant

From-scratch implementation of **TurboQuant** — near-optimal online vector quantization from the [paper](https://arxiv.org/abs/2504.19874) by Zandieh, Daliri, Hadian & Mirrokni (Google Research, ICLR 2026).

TurboQuant compresses high-dimensional vectors (e.g. LLM KV cache embeddings) to low bit-widths while preserving inner products and minimizing MSE — with no training or data-dependent preprocessing.

## How it works

1. **Random rotation** — multiply input by a Haar-random orthogonal matrix, so each coordinate follows a known Beta distribution (regardless of input)
2. **Optimal scalar quantization** — apply precomputed Lloyd-Max centroids per coordinate
3. **QJL residual correction** (for inner products) — quantize the residual with a 1-bit Quantized Johnson-Lindenstrauss transform to remove bias

Two variants:
- `TurboQuantMSE` — minimizes reconstruction MSE (Algorithm 1)
- `TurboQuantProd` — unbiased inner product estimation (Algorithm 2)

## Results

Empirical distortion vs. paper's theoretical bounds (d=1536, 500 samples):

| Bits | D_mse (ours) | D_mse (bound) |
|------|-------------|---------------|
| 1    | 0.363       | 0.36          |
| 2    | 0.117       | 0.117         |
| 3    | 0.035       | 0.03          |
| 4    | 0.009       | 0.009         |

## Usage

```bash
pip install numpy scipy
python demo.py
```

```python
from turboquant import TurboQuantMSE, TurboQuantProd

# MSE-optimal quantizer: 1536 dimensions, 3 bits per coordinate
tq = TurboQuantMSE(d=1536, b=3, seed=42)
idx = tq.quantize(x)          # x is a unit vector
x_hat = tq.dequantize(idx)    # reconstructed vector

# Inner-product quantizer (unbiased)
tq_ip = TurboQuantProd(d=1536, b=3, seed=42)
idx, qjl, gamma = tq_ip.quantize(x)
x_hat = tq_ip.dequantize(idx, qjl, gamma)
# y @ x_hat is an unbiased estimate of y @ x
```

## Files

- `turboquant.py` — core implementation (Lloyd-Max, TurboQuantMSE, TurboQuantProd)
- `demo.py` — reproduces distortion bounds from Theorems 1 & 2

## Reference

```
@inproceedings{zandieh2025turboquant,
  title={TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate},
  author={Zandieh, Amir and Daliri, Majid and Hadian, Majid and Mirrokni, Vahab},
  booktitle={ICLR},
  year={2026}
}
```
