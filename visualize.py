"""
Figures from a finished run:
  fig_hand_predictions.png  test hands in the personal frame: landmarks, GT and predicted
                            acupoints, circle radius = predicted sigma
  fig_comparison.png        3D error per method and the palm-size quartile analysis
  python visualize.py --run run
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from synth_hands import BONES, ACUPOINTS
from hand_frame import hand_frame, to_frame


def hand_figure(run):
    z = np.load(os.path.join(run, "full_test_predictions.npz"))
    o, R, s = hand_frame(z["lm"], z["left"])
    Q, G, Pr = (to_frame(z[k], o, R, s) for k in ["lm", "gt", "pred"])
    sig = z["sigma"]
    N = len(Q)
    idx = list(np.linspace(0, N - 1, 6).astype(int)) + list(np.where(z["occ"])[0][:2])
    idx = (idx + list(range(N)))[:8]
    fig, axs = plt.subplots(2, 4, figsize=(16, 8))
    for ax, n in zip(axs.flat, idx):
        for p, c in BONES:
            ax.plot(Q[n, [p, c], 1], Q[n, [p, c], 0], "-", color="0.6", lw=1.5)
        ax.scatter(Q[n, :, 1], Q[n, :, 0], s=10, c="0.3", zorder=3)
        for k in range(7):
            ax.scatter(G[n, k, 1], G[n, k, 0], marker="x", c="tab:green", s=50, zorder=4)
            ax.scatter(Pr[n, k, 1], Pr[n, k, 0], marker="o", facecolor="none",
                       edgecolor="tab:red", s=40, zorder=5)
            ax.add_patch(plt.Circle((Pr[n, k, 1], Pr[n, k, 0]), 2 * sig[n, k],
                                    color="tab:red", alpha=0.12))
            ax.annotate(ACUPOINTS[k], (Pr[n, k, 1], Pr[n, k, 0]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
        err = np.linalg.norm(z["pred"][n] - z["gt"][n], axis=-1).mean() * 1000
        ax.set_title(f"test frame {n}{' (occluded)' if z['occ'][n] else ''}\nmean err {err:.1f} mm", fontsize=9)
        ax.set_aspect("equal"); ax.invert_xaxis(); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Personal hand frame (y_h horizontal, x_h up). Green x = ground truth, "
                 "red o = prediction, shaded = 2σ uncertainty", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(run, "fig_hand_predictions.png"), dpi=130)


def comparison_figure(run):
    r = json.load(open(os.path.join(run, "results.json")))
    names = ["B1_fixed_rules", "Prior_only_fitted", "NoPersonalization", "w/o_prior",
             "w/o_profile", "w/o_L_anat", "Full"]
    names = [n for n in names if n in r]
    m = [r[n]["MDE3D_mm"] for n in names]
    sd = [r[n].get("MDE3D_mm_std", 0) for n in names]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.5))
    cols = ["0.6"] * (len(names) - 1) + ["#2a6fdb"]
    a1.barh(names, m, xerr=sd, color=cols)
    for i, v in enumerate(m):
        a1.text(v + 0.15, i, f"{v:.2f}", va="center", fontsize=9)
    a1.set_xlabel("Mean 3D error on unseen subjects (mm)"); a1.invert_yaxis()
    a1.axvline(5, ls="--", c="tab:red", lw=1); a1.text(5.05, len(names) - 0.6, "5 mm target", color="tab:red", fontsize=8)
    x = np.arange(len(names)); w = 0.38
    a2.bar(x - w / 2, [r[n]["MDE_small_hands"] for n in names], w, label="smallest 25% palms")
    a2.bar(x + w / 2, [r[n]["MDE_large_hands"] for n in names], w, label="largest 25% palms")
    a2.set_xticks(x); a2.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    a2.set_ylabel("Mean 3D error (mm)"); a2.legend(frameon=False)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(run, "fig_comparison.png"), dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default=".")
    a = ap.parse_args()
    hand_figure(a.run); comparison_figure(a.run)
    print("figures written to", a.run)
