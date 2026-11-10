"""The matching figure of Chapter 2 (comparing-distributions), section "The Wasserstein distance".

Eight points of a generator (circles) matched to eight points of the unit circle (dots). Left, the points are matched in the
order in which they were drawn. Right, the matching of least average distance, found by an assignment solver: that average is
W1 between the two clouds.

usage: python -m chapter2.transport_plan   # writes figures/chapter2/transport-plan.png and results/chapter2/transport-plan.json
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from lab import FIGURES, results
from lab.plotstyle import plt, save

N, SEED = 8, 3
rng = np.random.default_rng(SEED)
angle = rng.permutation(2 * np.pi * (np.arange(N) + rng.uniform(-0.3, 0.3, N)) / N)
data = np.stack([np.cos(angle), np.sin(angle)], 1)
angle_g = rng.permutation(2 * np.pi * (np.arange(N) + rng.uniform(-0.3, 0.3, N)) / N)
model = np.array([0.35, 0.15]) + 0.62 * np.stack([np.cos(angle_g), np.sin(angle_g)], 1)
cost = np.linalg.norm(model[:, None] - data[None], axis=2)
best = linear_sum_assignment(cost)[1]
panels = {"drawn_order": np.arange(N), "best": best}
average = {k: float(cost[np.arange(N), m].mean()) for k, m in panels.items()}
print(average)
results.save("chapter2", "transport-plan", average, seed=SEED, script=__file__, config={"points": N})

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), dpi=160)
t = np.linspace(0, 2 * np.pi, 400)
for ax, (key, match), title in zip(axes, panels.items(), ("Matched in the order drawn", "Best matching")):
    ax.plot(np.cos(t), np.sin(t), color="black", lw=0.8, alpha=0.3)
    for i, j in enumerate(match):
        ax.plot(*zip(model[i], data[j]), color="black", lw=1.2, zorder=1)
    ax.plot(*data.T, "o", color="black", ms=6.5, zorder=3)
    ax.plot(*model.T, "o", mfc="white", mec="black", mew=1.4, ms=6.5, zorder=3)
    ax.set_title(title, fontsize=10)
    ax.text(0, -1.32, f"Average distance ${average[key]:.2f}$", ha="center", va="center", fontsize=10)
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.45, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
fig.tight_layout()
out = FIGURES / "chapter2" / "transport-plan.png"
out.parent.mkdir(parents=True, exist_ok=True)
save(fig, out, transparent=True)
print("written", out)
