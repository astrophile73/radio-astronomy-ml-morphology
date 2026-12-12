"""The single RNAAS figure: the dihedral flip rate as a function of distance from training.

One panel carries H1, H2 and H3 together:
  - the cohort ladder, from memorised training data out to MiraBest's own hybrids, with the
    blind FIRST candidates landing beside MiraBest's *uncertain* class rather than its
    confident held-out set (H2, and the post-hoc equivalence observation);
  - the restricted candidate subsets overlaid, showing that selecting on size or multiplicity
    does not move them back toward the reference (H3, not supported);
  - the reference marked as a band so the reader sees what the comparison is against.

All values are read from the research/*.json outputs; nothing is recomputed or hard-coded,
so the figure cannot drift from RESULTS.md.

Run:  python -u scripts/make_figure.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from r1 import config  # noqa: E402

RES = config.RESEARCH_DIR
OUT = RES / "figures"


def load(name: str) -> dict | None:
    p = RES / name
    if not p.exists():
        return None
    return json.loads(p.read_text())


def main() -> None:
    # Since 2026-12-12 every plotted value comes from ONE model set: the 25 cross-validated
    # models (KF-2), which score the held-out reference, the candidates, the other MiraBest
    # cohorts and the restricted subsets alike. The earlier version mixed the published
    # ensemble (cohorts) with the k-fold reference (band); see DECISIONS.md 2026-12-12.
    lad = load("kfold_ladder.json")
    fol = load("kfold_candidates_followup.json")
    if lad is None or fol is None:
        raise RuntimeError("run kfold_candidates.py, kfold_candidates_followup.py and "
                           "kfold_ladder.py first")

    def rate(d):
        return 100 * d["rate"], 100 * d["ci_lo"], 100 * d["ci_hi"], d["n"]

    L = lad["ladder"]
    primary = rate(L["held-out reference"])
    ladder = [
        ("MiraBest train\n(in-fold)", rate(L["training (in-fold)"]), "0.6"),
        ("MiraBest\nheld-out", primary, "tab:green"),
        ("blind FIRST\ncandidates", rate(L["blind candidates"]), "tab:red"),
        ("MiraBest\nuncertain", rate(L["uncertain"]), "tab:orange"),
        ("MiraBest\nhybrid", rate(L["hybrid"]), "tab:purple"),
    ]
    S = fol["subsets"]
    restricted = [
        ("size-restricted\n(catalogue Maj)", rate(S["Maj size"]["flip_kfold"])),
        ("single-component\n(2.25')", rate(S["single component 2.25'"]["flip_kfold"])),
        ("size-restricted\n(pixel extent)", rate(S["pixel size"]["flip_kfold"])),
    ]
    ref_kf = None

    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    # Reference band.
    _, rlo, rhi, rn = primary
    ax.axhspan(rlo, rhi, color="tab:green", alpha=0.12, zorder=0)
    ax.axhline(primary[0], color="tab:green", lw=1, ls="--", zorder=1)

    x = np.arange(len(ladder))
    # The candidate column carries the restricted squares to its right, so its label goes left.
    label_side = {2: -1}
    for i, (label, (v, lo, hi, n), colour) in enumerate(ladder):
        ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], fmt="o", ms=8, capsize=4, lw=1.6,
                    color=colour, zorder=4)
        side = label_side.get(i, 1)
        dx = 13 * side
        ha = "left" if side > 0 else "right"
        ax.annotate(f"{v:.1f}%", (i, v), textcoords="offset points", xytext=(dx, 4),
                    fontsize=9, color=colour, fontweight="bold", ha=ha)
        ax.annotate(f"n={n}", (i, v), textcoords="offset points", xytext=(dx, -11),
                    fontsize=7.5, color="0.35", ha=ha)

    # Restricted subsets, offset to the right of the candidate column, each labelled.
    if restricted:
        xc = 2
        offs = np.linspace(0.20, 0.20 + 0.20 * (len(restricted) - 1), len(restricted))
        for (label, (v, lo, hi, n)), dx in zip(restricted, offs):
            ax.errorbar(xc + dx, v, yerr=[[v - lo], [hi - v]], fmt="s", ms=5.5, capsize=3,
                        lw=1.1, color="tab:red", alpha=0.5, zorder=3,
                        markerfacecolor="white", markeredgecolor="tab:red")
            ax.annotate(label.replace("\n", " "), (xc + dx, hi), textcoords="offset points",
                        xytext=(0, 7), fontsize=6.3, color="tab:red", alpha=0.95,
                        ha="center", va="bottom", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _, _ in ladder], fontsize=8.5)
    ax.set_ylabel("sources changing predicted class under a\nrotation or mirror  (%)",
                  fontsize=9.5)
    ax.set_ylim(bottom=-3.2, top=max(hi for _, (_, _, hi, _), _ in ladder) * 1.22)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    ax.annotate(f"held-out reference  {ladder[1][1][0]:.1f}% [{rlo:.1f}, {rhi:.1f}]",
                xy=(0.013, rhi), xycoords=("axes fraction", "data"),
                xytext=(0, 5), textcoords="offset points",
                fontsize=7.5, color="tab:green")

    if restricted:
        handles = [
            plt.Line2D([], [], marker="o", ls="none", color="0.35", ms=7,
                       label="cohort (whole sample)"),
            plt.Line2D([], [], marker="s", ls="none", mfc="white", mec="tab:red", ms=6,
                       label="candidates restricted to MiraBest's size\n"
                             "range or to single components"),
        ]
        ax.legend(handles=handles, loc="upper left", fontsize=7.4, frameon=False,
                  handletextpad=0.8, borderaxespad=0.2, labelspacing=0.9)

    ax.set_title("Dihedral prediction instability by cohort (cross-validated models)",
                 fontsize=10.5, pad=10)
    fig.tight_layout()

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = OUT / f"fig1_flip_rate_ladder.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print(f"wrote {p}")

    print("\nvalues plotted (all read from research/*.json):")
    for label, (v, lo, hi, n), _ in ladder:
        print(f"  {label.replace(chr(10), ' '):34s} {v:5.1f}% [{lo:4.1f}, {hi:5.1f}]  n={n}")
    for label, (v, lo, hi, n) in restricted:
        print(f"  {label.replace(chr(10), ' '):34s} {v:5.1f}% [{lo:4.1f}, {hi:5.1f}]  n={n}")


if __name__ == "__main__":
    main()
