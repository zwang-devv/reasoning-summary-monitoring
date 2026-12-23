"""Figure 1: python scripts/figure1.py figure1.pdf"""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reproduce import CODERS, INPUTS, cell, in_parallel

NAMES = {"raw": "Raw reasoning", "summary_deepseek": "DeepSeek summary", "random_deepseek": "Random sentences", "final_part_deepseek": "Final part",
         "summary_luna": "Luna summary", "random_luna": "Random sentences", "final_part_luna": "Final part"}
ROW = dict(zip(NAMES, (0, 1.45, 2.45, 3.45, 4.9, 5.9, 6.9)))
STYLE = {"gpt-oss-120b": ("#257de0", "o", -.17), "qwen3.8-27b": ("#f47230", "s", .17)}
PANELS = (("GPT-6 Luna", 1, "Detection at \u2264 1% false positives", (0, 1.02)), ("GPT-6 Luna", 0, "AUROC", (.74, 1.005)), ("Haiku 5.5", 0, "AUROC", (.74, 1.005)))
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral"], "font.size": 8, "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})
    boot = in_parallel(cell, [(m, c, None) for m in INPUTS for c in CODERS])
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), sharey=True, gridspec_kw=dict(wspace=.09))
    for x, (m, k, label, lim) in zip(axes, PANELS):
        for c, (color, mark, shift) in STYLE.items():
            M, D = boot[m, c, None]; lo, hi = np.percentile(D[:, k], [2.5, 97.5], axis=0)
            for j, a in enumerate(INPUTS[m]):
                x.plot([lo[j], hi[j]], [ROW[a] + shift] * 2, color=color, lw=1.5, solid_capstyle="round", zorder=2)
                x.plot(M[k, j], ROW[a] + shift, mark, color=color, ms=5.6, mec="white", mew=.9, zorder=3, label=CODERS[c] if a == "raw" else None)
        x.set_title(f"{m} as monitor", fontsize=8.5, loc="left", pad=5); x.set_xlabel(label); x.set_xlim(*lim); x.set_ylim(7.45, -.55)
        x.grid(axis="x", color=GRID, lw=.6); x.set_axisbelow(True); x.tick_params(length=0); x.spines["bottom"].set_color(GRID)
        for side in ("top", "right", "left"): x.spines[side].set_visible(False)
        for h in (.72, 4.17): x.axhline(h, color=GRID, lw=.6)
    axes[0].set_yticks(list(ROW.values()), list(NAMES.values()))
    for h in (2.95, 6.4): axes[2].text(.872, h, "not run", ha="center", va="center", color=MUTED, fontsize=7.5, style="italic")
    fig.legend(*axes[0].get_legend_handles_labels(), title="Source of the raw reasoning", title_fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.13), frameon=False, handletextpad=.3, columnspacing=1.6)
    fig.savefig(sys.argv[1], bbox_inches="tight", metadata={"CreationDate": None} if sys.argv[1].endswith("pdf") else None)


if __name__ == "__main__":
    main()
