"""The cohort ladder and confidence comparison under the KF-2 models (EXPLORATORY).

KF-2 put the candidates and the held-out reference on one model set. This scores the other
ladder cohorts with the same saved fold ensembles, so the figure can rest on one model set:
  - "training": each fold ensemble on its own training sources (memorised data);
  - MiraBest's uncertain and hybrid classes, which no fold model saw.
It also gives the median confidence |P_tta - 0.5| for candidates and reference, and the flip
rate within bins of confidence, all from the KF-2 tensors.

Rates for cohorts scored by several fold ensembles are averaged per source over those
ensembles, then bootstrapped over sources, as in KF-2.

Run after scripts/kfold_candidates.py:  python -u scripts/kfold_ladder.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from r1 import config, data, diagnostics, models  # noqa: E402

KF = config.RESEARCH_DIR / "_kfold"
W = KF / "weights"


def boot(x, stat=np.mean, nb=10_000, seed=config.SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(nb, len(x)))
    v = np.array([stat(x[i]) for i in idx]) if stat is not np.mean else x[idx].mean(axis=1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def summary(per_source):
    lo, hi = boot(per_source)
    return {"n": int(len(per_source)), "rate": float(per_source.mean()), "ci_lo": lo, "ci_hi": hi}


def main() -> None:
    fold = np.load(KF / "fold_assignment.npy")
    conf = data.cohort("confident")
    Xconf = data.mirabest_images(conf)
    Xunc = data.mirabest_images(data.cohort("uncertain"))
    Xhyb = data.mirabest_images(data.cohort("hybrid"))

    train_flags = np.full((5, len(conf)), np.nan)
    unc, hyb = [], []
    for f in range(5):
        ens = models.load_ensemble([W / f"fold{f}_seed{s}.pth" for s in range(5)])
        tr = fold != f
        train_flags[f, tr] = diagnostics.dihedral_flip_flags(models.predict_views(Xconf[tr], ens))
        unc.append(diagnostics.dihedral_flip_flags(models.predict_views(Xunc, ens)))
        hyb.append(diagnostics.dihedral_flip_flags(models.predict_views(Xhyb, ens)))
        print(f"fold {f} scored", flush=True)

    vr = np.load(KF / "kfold2_ref_view_probs.npy")
    vc = np.load(KF / "kfold2_cand_view_probs.npy")
    out = {"ladder": {
        "training (in-fold)": summary(np.nanmean(train_flags, axis=0)),
        "held-out reference": summary(diagnostics.dihedral_flip_flags(vr).astype(float)),
        "blind candidates": summary(np.stack([diagnostics.dihedral_flip_flags(vc[f])
                                              for f in range(5)]).mean(axis=0)),
        "uncertain": summary(np.stack(unc).mean(axis=0)),
        "hybrid": summary(np.stack(hyb).mean(axis=0)),
    }}
    print("\nflip-rate ladder, KF-2 models")
    for k, r in out["ladder"].items():
        print(f"  {k:22s} n={r['n']:5d}  {100*r['rate']:5.1f}% [{100*r['ci_lo']:4.1f}, "
              f"{100*r['ci_hi']:5.1f}]")

    # median confidence |P_tta - 0.5|
    amb_r = np.abs(models.tta_mean(vr) - 0.5)
    amb_c = np.stack([np.abs(models.tta_mean(vc[f]) - 0.5) for f in range(5)]).mean(axis=0)
    out["median_confidence"] = {
        "reference": {"median": float(np.median(amb_r)), "ci": boot(amb_r, np.median, 2000)},
        "candidates": {"median": float(np.median(amb_c)), "ci": boot(amb_c, np.median, 2000)}}
    print("\nmedian |P_tta - 0.5|: reference "
          f"{np.median(amb_r):.3f} {out['median_confidence']['reference']['ci']}, candidates "
          f"{np.median(amb_c):.3f} {out['median_confidence']['candidates']['ci']}")

    # flip rate within confidence bins, pooled over fold ensembles (each fold's candidates
    # with that fold's own confidence; reference with its own)
    fr = diagnostics.dihedral_flip_flags(vr)
    fc = np.concatenate([diagnostics.dihedral_flip_flags(vc[f]) for f in range(5)])
    ac = np.concatenate([np.abs(models.tta_mean(vc[f]) - 0.5) for f in range(5)])
    out["flip_by_confidence"] = []
    print("\nflip rate by |P_tta - 0.5| bin (candidates pooled over 5 fold ensembles)")
    for lo, hi in [(0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5001)]:
        mc, mr = (ac >= lo) & (ac < hi), (amb_r >= lo) & (amb_r < hi)
        rc = diagnostics.rate_with_ci(fc[mc]) if mc.any() else None
        rr = diagnostics.rate_with_ci(fr[mr]) if mr.any() else None
        out["flip_by_confidence"].append({"bin": [lo, hi], "candidates": rc, "reference": rr})
        f = lambda r: "-" if r is None else (f"{100*r['rate']:5.1f}% [{100*r['ci_lo']:4.1f},"
                                             f"{100*r['ci_hi']:5.1f}] n={r['n']}")
        print(f"  [{lo:.1f},{hi:.1f})  candidates {f(rc):30s} reference {f(rr)}")

    p = config.RESEARCH_DIR / "kfold_ladder.json"
    p.write_text(json.dumps(out, indent=2, default=float))
    print(f"\nWrote {p}")


if __name__ == "__main__":
    main()
