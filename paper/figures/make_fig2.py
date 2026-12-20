"""Plot the error left after repair against the error added to clean inputs. Read ext21/tables.json, and ext21/review.json for
MTSClean, and write fig2_tradeoff.png beside this script.
Usage: python make_fig2.py"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = os.environ.get("TSR_V2_RES") or str(HERE.parents[1] / "ts_repair" / "results_fx0")
T = json.load(open(os.path.join(SRC, "ext21", "tables.json")))
R = json.load(open(os.path.join(SRC, "ext21", "review.json")))          # MTSClean is evaluated by review_ext21.py only
LAB = {"v2": "SynRepair", "calSHoT": "SHoTClean", "lazy_syn": "Fixed rule", "MTCSC": "MTCSC", "SCREEN": "SCREEN",
       "SpeedAcc": "SpeedAcc", "EWMA": "EWMA", "LsGreedy": "LsGreedy", "mtsclean": "MTSClean"}
MARK = {"v2": "o", "calSHoT": "s", "lazy_syn": "D", "MTCSC": "^", "SCREEN": "v", "SpeedAcc": "<", "EWMA": ">", "LsGreedy": "P",
        "mtsclean": "h"}
FOCAL, OTHER = "#1b5fa8", "#8c8c8c"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
                     "ytick.direction": "out", "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})


def stats(panel, m):
    E, Cl = T["groups"][panel]["effects"], T["groups"]["clean"]["effects"]
    if m == "mtsclean":
        E, Cl = R["effects"][panel], R["effects"]["clean"]
    y = np.array([E[n][m] / E[n]["identity"] for n in E])
    x = np.array([Cl[n][m] for n in E])
    return np.percentile(x, [25, 50, 75]), np.percentile(y, [25, 50, 75])


fig, axes = plt.subplots(1, 2, figsize=(5.4, 3.0))
for ax, (panel, title) in zip(axes, (("whole", "Whole-row errors"), ("single", "Single-channel errors"))):
    ax.axhline(1.0, color="#9a9a9a", lw=0.8, ls="--", zorder=0)
    for m in LAB:
        (x25, x50, x75), (y25, y50, y75) = stats(panel, m)
        foc = m == "v2"
        c = FOCAL if foc else OTHER
        ax.errorbar(x50, y50, xerr=[[x50 - x25], [x75 - x50]], yerr=[[y50 - y25], [y75 - y50]], fmt=MARK[m], color=c,
                    ms=6.5 if foc else 5, mfc=c if foc else "white", mec=c, mew=1.0, elinewidth=1.3 if foc else 0.6,
                    ecolor=c if foc else "#b5b5b5", capsize=0, zorder=4 if foc else 3)
    ax.set_title(title, loc="left")
    ax.set_xlabel("NRMSE added to clean inputs")
    ax.set_xlim(-0.02, 0.72)
    lx, lha = (0.52, "left") if panel == "whole" else (0.715, "right")   # clear of the error bars of each panel
    ax.text(lx, 1.0, "unrepaired", ha=lha, va="bottom", fontsize=7, color="#6b6b6b")
axes[0].set_ylim(0, 1.32)
axes[1].set_ylim(0, 2.75)
axes[0].set_ylabel("Relative NRMSE after repair")
for ax, letter, dx in ((axes[0], "a", -0.24), (axes[1], "b", -0.18)):
    ax.text(dx, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
handles = [Line2D([], [], marker=MARK[m], ls="", color=FOCAL if m == "v2" else OTHER,
                  mfc=FOCAL if m == "v2" else "white", mec=FOCAL if m == "v2" else OTHER, mew=1.0,
                  ms=6 if m == "v2" else 5, label=LAB[m]) for m in LAB]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, handletextpad=0.3, columnspacing=1.2,
           bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.5)
fig.savefig(HERE / "fig2_tradeoff.png")
