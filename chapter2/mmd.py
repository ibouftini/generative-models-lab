"""The MMD numbers of Chapter 2 (comparing-distributions).

1. Rate (section "Convergence with the number of samples"). MMD between two samples of size n of the standard Gaussian in R^16, on the same samples as chapter2.rates, with
   one Gaussian kernel exp(-|x - y|^2 / (2 l^2)) of width l = 4 (the square root of the dimension). Both samples enter as
   empirical distributions, so E MMD^2 = 2 (K - a) / n with K = kernel(x, x) and a the mean kernel of two draws.
2. Range (section "Distributions that do not overlap"). MMD^2 between two uniforms of width 1/2 shifted by theta, with the five kernels of Chapter 1, by quadrature.

usage: python -m chapter2.mmd   # writes results/chapter2/mmd.json (under a minute on a laptop CPU)
"""
import numpy as np
import torch

from chapter1.memorization import BANDWIDTHS
from chapter2.rates import REPEATS, SIZES, sample
from lab import results

GAUSS, WIDTH = "Gaussian in R^16 (m = 16)", 4.0
DELTA, SHIFTS, GRID = 0.5, (0.0, 0.25, 0.5, 1.0, 1.5, 3.0), 2000


def mmd(x, y):
    k = lambda a, b: torch.exp(-torch.cdist(a, b).pow(2) / (2 * WIDTH ** 2)).mean()  # noqa: E731
    return float((k(x, x) + k(y, y) - 2 * k(x, y)).clamp_min(0).sqrt())


def uniforms(theta):
    """MMD^2 between U[-D/2, D/2] and the same shifted by theta (midpoint rule)."""
    x = ((np.arange(GRID) + 0.5) / GRID - 0.5) * DELTA
    diff = x[:, None] - x[None]
    mean = lambda t: sum(np.exp(-(diff - t) ** 2 / (2 * h * h)).mean() for h in BANDWIDTHS)  # noqa: E731
    return float(2 * mean(0.0) - 2 * mean(theta))


if __name__ == "__main__":
    w = np.array([[mmd(*(s.double() for s in sample(GAUSS, n, r))) for n in SIZES] for r in range(REPEATS)])
    x = np.log(SIZES)
    slopes = np.polyfit(x, np.log(w).T, 1)[0]
    numbers = {"rate": {"sizes": SIZES, "mean_mmd": w.mean(0).tolist(),
                        "slope": float(np.polyfit(x, np.log(w.mean(0)), 1)[0]),
                        "slope_se": float(slopes.std(ddof=1) / REPEATS ** 0.5)},
               "uniforms": {f"{t:g}": uniforms(t) for t in SHIFTS}}
    print(numbers)
    print("written", results.save("chapter2", "mmd", numbers, seed=0, script=__file__,
                                  config={"data": GAUSS, "kernel_width": WIDTH, "repeats": REPEATS, "delta": DELTA,
                                          "uniform_kernel_widths": BANDWIDTHS}))
