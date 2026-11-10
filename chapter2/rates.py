"""The rate lab of Chapter 2 (comparing-distributions), section "Convergence with the number of samples": how fast does the
Wasserstein distance between two samples shrink with their size n?

For two independent samples of size n from the same distribution P, the exact W1 between their empirical
distributions is an optimal assignment (Birkhoff: with equal weights, an optimal coupling is a permutation),
computed with scipy. Its expectation shrinks at the same rate as E W1(P_n, P), up to a factor 2:
E W1(P_n, P) <= E W1(P_n, P'_n) <= 2 E W1(P_n, P).

Distributions (lab.data): a closed curve in R^16 (intrinsic dimension 1), a standard Gaussian in R^16 (dimension 16),
and MNIST digits (p = 784; two disjoint random subsets of the training set).
The fitted log-log slope is compared with -1/m: about -1/2 for the curve; much flatter in high dimension.
Repeat s uses seed s at every size, so each repeat gives one slope; their spread gives the standard error.

usage:
  python -m chapter2.rates run       # writes results/chapter2/rates.json (a few minutes on a laptop CPU)
  python -m chapter2.rates figure    # writes figures/chapter2/rates.png
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from lab import FIGURES, data, results

SIZES = [50, 100, 200, 400, 800, 1600, 3200]
REPEATS = 20
WORKERS = int(os.environ.get("LAB_WORKERS", 1))  # each worker holds its own copy of MNIST (about 200 MB)


def w1(a, b):
    cost = torch.cdist(a.double(), b.double()).numpy()
    rows, cols = linear_sum_assignment(cost)
    return cost[rows, cols].mean()


@lru_cache(maxsize=1)
def _mnist():
    return data.mnist(True)[0]


def sample(name, n, s):
    if name.startswith("curve"):
        return data.curve(n, 16, seed=s), data.curve(n, 16, seed=10_000 + s)
    if name.startswith("Gaussian"):
        p = int(name.split("^")[1].split()[0])
        return data.gaussian(n, p, seed=s), data.gaussian(n, p, seed=10_000 + s)
    mnist = _mnist()
    return tuple(mnist[torch.randperm(len(mnist), generator=torch.Generator().manual_seed(s))[:2 * n]].split(n))


def one_repeat(job):
    name, s = job
    torch.set_num_threads(1)
    return [float(w1(*sample(name, n, s))) for n in SIZES]


def run():
    names = ["curve in R^16 (m = 1)", "Gaussian in R^16 (m = 16)", "MNIST digits (p = 784)"]
    jobs = [(name, s) for name in names for s in range(REPEATS)]
    if WORKERS == 1:
        values = [one_repeat(job) for job in jobs]
    else:
        with ProcessPoolExecutor(WORKERS) as pool:
            values = list(pool.map(one_repeat, jobs))
    values = np.array(values).reshape(len(names), REPEATS, len(SIZES))
    numbers, x = {}, np.log(SIZES)
    for name, w in zip(names, values):
        slope = float(np.polyfit(x, np.log(w.mean(0)), 1)[0])
        per_repeat = np.polyfit(x, np.log(w).T, 1)[0]
        numbers[name] = {"sizes": SIZES, "mean_w1": w.mean(0).tolist(), "sd_w1": w.std(0, ddof=1).tolist(),
                         "slope": slope, "slope_se": float(per_repeat.std(ddof=1) / REPEATS ** 0.5),
                         "slope_last_4": float(np.polyfit(x[-4:], np.log(w.mean(0)[-4:]), 1)[0]),
                         "dimension_read": -1 / slope}
        print(f"{name:28s} slope {slope:.4f} +- {numbers[name]['slope_se']:.4f}, read as dimension {-1 / slope:.1f}, "
              f"W1 ratio {w.mean(0)[-1] / w.mean(0)[0]:.3f}", flush=True)
    path = results.save("chapter2", "rates", numbers, seed=0, script=__file__,
                        config={"sizes": SIZES, "repeats": REPEATS, "estimator": "exact W1 between two samples"})
    print("written", path)


def figure():
    from lab.plotstyle import plt, save, tex_number

    nums = results.load("chapter2", "rates")["numbers"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    styles = ["-", (0, (6, 4)), (0, (1.5, 3))]
    markers = ["o", "s", "^"]
    short = {"curve in R^16 (m = 1)": r"curve in $\mathbb{R}^{16}$", "Gaussian in R^16 (m = 16)": r"Gaussian in $\mathbb{R}^{16}$",
             "MNIST digits (p = 784)": "MNIST digits"}
    offsets = [1.0, 1.10, 0.89]  # vertical nudges so that the two flat lines keep separate labels
    for name, ls, mk, dy in zip(short, styles, markers, offsets):
        v = nums[name]
        sizes, w = np.array(v["sizes"]), np.array(v["mean_w1"])
        rel = w / w[0]
        ax.plot(sizes, rel, color="black", lw=1.8, ls=ls, marker=mk, ms=4.5, mfc="white", zorder=3)
        ax.errorbar(sizes, rel, yerr=np.array(v["sd_w1"]) / w[0], fmt="none", ecolor="black", elinewidth=0.9, capsize=2.5)
        ax.text(sizes[-1] * 1.12, rel[-1] * dy, f"{short[name]}, slope ${v['slope']:.3f}$", va="center", fontsize=8.5)
    ref = np.array([SIZES[0], SIZES[-1]], float)
    ax.plot(ref, (ref / ref[0]) ** -0.5, color="black", lw=0.8, alpha=0.45)
    ax.text(110, (110 / ref[0]) ** -0.5 * 0.86, "slope $-1/2$", fontsize=8, alpha=0.7, rotation=-24)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(SIZES[0] * 0.8, SIZES[-1] * 12)
    ticks = [0.15, 0.2, 0.3, 0.5, 0.7, 1.0]
    ax.set_yticks(ticks, [tex_number(t) for t in ticks])
    ax.set_yticks([], minor=True)
    ax.set_xticks(SIZES, [tex_number(n) for n in SIZES])
    ax.set_xticks([], minor=True)
    ax.set_xlabel("Sample size $n$")
    ax.set_ylabel("$W_1$ between two samples\n(relative to $n = 50$)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = FIGURES / "chapter2" / "rates.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    save(fig, out, transparent=True)
    print("written", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "figure"])
    run() if ap.parse_args().cmd == "run" else figure()
