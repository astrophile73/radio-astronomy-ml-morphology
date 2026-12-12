"""KF-2: score the blind candidates with the same 25 k-fold models that give the reference.

Criteria pre-specified and committed in research/DECISIONS.md (2026-12-12, commit 0d4639d)
before this script was run. KF-1a compared candidates scored by the published ensemble with
a reference from the k-fold models. KF-2 removes that model-set term.

The 25 models are retrained with the identical recipe, folds and seeds as
scripts/kfold_reference.py, because KF-1 did not save its weights. Each fold's 5-seed
ensemble scores its own held-out sources (the reference) and all 1996 candidates. The new
weights are saved this time, in research/_kfold/weights/ (gitignored).

Run (GPU):  python -u scripts/kfold_candidates.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from r1 import config, data, diagnostics, models  # noqa: E402
from kfold_reference import stratified_folds, train_one  # noqa: E402

OUT = config.RESEARCH_DIR / "_kfold"
WDIR = OUT / "weights"
FOLDS, SEEDS, EPOCHS, BATCH = 5, 5, 25, 32


# Same score definitions as scripts/review_crosschecks.py check C (that file runs on import).
SCORES = {   # higher = less reliable / more out-of-distribution
    "flip (binary)": lambda vp: diagnostics.dihedral_flip_flags(vp).astype(float),
    "view spread (std over 8 views)": lambda vp: vp.mean(axis=1).std(axis=0),
    "confidence, identity view (MSP)": lambda vp: 0.5 - np.abs(vp[0].mean(axis=0) - 0.5),
    "confidence, TTA mean": lambda vp: 0.5 - np.abs(models.tta_mean(vp) - 0.5),
    "seed spread (std over 5 seeds)": lambda vp: vp[0].std(axis=0),
}


def auroc(pos, neg):
    """Mann-Whitney AUROC, ties counted half."""
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def boot_mean_ci(x: np.ndarray, nb: int = 10_000, seed: int = config.SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(nb, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarise(name, cand_flags, ref_flags):
    """cand_flags: (FOLDS, n_cand) bool; ref_flags: (n_ref,) bool."""
    per_cand = cand_flags.mean(axis=0)
    c = {"rate": float(per_cand.mean())}
    c["ci_lo"], c["ci_hi"] = boot_mean_ci(per_cand)
    c["per_fold"] = [float(r) for r in cand_flags.mean(axis=1)]
    r = diagnostics.rate_with_ci(ref_flags)
    gap = 100 * (c["rate"] - r["rate"])
    disjoint = not diagnostics.intervals_overlap(c, r)
    verdict = "PASS" if (gap >= 10.0 and disjoint) else "FAIL"
    print(f"  {name:24s} candidates {100*c['rate']:5.1f}% [{100*c['ci_lo']:4.1f}, "
          f"{100*c['ci_hi']:4.1f}]  reference {100*r['rate']:5.1f}% [{100*r['ci_lo']:4.1f}, "
          f"{100*r['ci_hi']:4.1f}]  gap {gap:+5.1f} pp  disjoint {disjoint}  -> {verdict}")
    print(f"  {'':24s} per-fold candidate rates: "
          + ", ".join(f"{100*v:.1f}" for v in c["per_fold"]))
    return {"candidates": c, "reference": r, "gap_pp": gap, "cis_disjoint": bool(disjoint),
            "verdict": verdict}


def main() -> None:
    device = models.device()
    print(f"=== KF-2 on {device} ===", flush=True)
    if device.type != "cuda":
        sys.exit("REFUSING: KF-1 ran on GPU; KF-2 must too, or a device term returns.")
    WDIR.mkdir(parents=True, exist_ok=True)

    rows = data.cohort("confident")
    X = data.mirabest_images(rows)
    y = rows.true_label.values.astype(int)
    fold = stratified_folds(y, FOLDS, config.SEED)
    cached_fold = np.load(OUT / "fold_assignment.npy")
    if not np.array_equal(fold, cached_fold):
        sys.exit("fold assignment differs from KF-1; stopping")
    Xc = data.candidate_images()
    print(f"{len(y)} reference sources, {len(Xc)} candidates", flush=True)

    vp_ref = np.zeros((8, SEEDS, len(y)))
    vp_cand = np.zeros((FOLDS, 8, SEEDS, len(Xc)))
    t_start = time.time()
    for f in range(FOLDS):
        te = fold == f
        ms = []
        for s in range(SEEDS):
            t0 = time.time()
            m = train_one(X[~te], y[~te], seed=1000 * f + s, epochs=EPOCHS, batch=BATCH,
                          device=device)
            torch.save(m.state_dict(), WDIR / f"fold{f}_seed{s}.pth")
            ms.append(m)
            print(f"  fold {f} seed {s}: {time.time()-t0:.0f}s", flush=True)
        vp_ref[:, :, te] = models.predict_views(X[te], ms)
        vp_cand[f] = models.predict_views(Xc, ms)
        del ms
        torch.cuda.empty_cache()
    print(f"total {time.time()-t_start:.0f}s", flush=True)
    np.save(OUT / "kfold2_ref_view_probs.npy", vp_ref)
    np.save(OUT / "kfold2_cand_view_probs.npy", vp_cand)

    # ---- KF-2c reproducibility against the cached KF-1 tensor
    vp_old = np.load(OUT / "kfold_view_probs.npy")
    f_old = diagnostics.dihedral_flip_flags(vp_old)
    f_new = diagnostics.dihedral_flip_flags(vp_ref)
    r_new = diagnostics.rate_with_ci(f_new)
    kf2c_ok = 0.094 <= r_new["rate"] <= 0.136
    acc_new = float(((models.tta_mean(vp_ref) > 0.5).astype(int) == y).mean())
    print("\nKF-2c reproducibility")
    print(f"  re-run reference flip {100*r_new['rate']:.2f}% (cached KF-1 11.4% [9.4, 13.6])"
          f"  max|dP| {np.abs(vp_ref-vp_old).max():.2e}  flags changed "
          f"{int((f_old != f_new).sum())}/{len(y)}  accuracy {100*acc_new:.1f}%"
          f"  -> {'PASS' if kf2c_ok else 'FAIL'}")

    print("\nKF-2 pre-specified criteria (gap >= 10 pp and disjoint 95% CIs)")
    cf = np.stack([diagnostics.dihedral_flip_flags(vp_cand[f]) for f in range(FOLDS)])
    cs = np.stack([diagnostics.seed_disagreement_flags(vp_cand[f]) for f in range(FOLDS)])
    kf2a = summarise("KF-2a dihedral flip", cf, f_new)
    kf2b = summarise("KF-2b seed disagreement", cs,
                     diagnostics.seed_disagreement_flags(vp_ref))
    print("  (P1-4's 15% ceiling fails regardless: reference "
          f"{100*kf2b['reference']['rate']:.1f}%)")

    # ---- exploratory, labelled
    print("\nEXPLORATORY (not pre-specified as pass/fail)")
    unc_c = np.stack([np.abs(models.tta_mean(vp_cand[f]) - 0.5) < 0.4 for f in range(FOLDS)])
    unc_r = np.abs(models.tta_mean(vp_ref) - 0.5) < 0.4
    ex_unc = summarise("|P_tta-0.5| < 0.4", unc_c, unc_r)

    # AUROC per fold (fold f's ensemble on candidates vs on its own held-out sources), so
    # both sides come from one 5-model ensemble; averaging scores over folds on the candidate
    # side only would smooth them and bias the comparison.
    ex_auc = {}
    for name, fn in SCORES.items():
        per = [auroc(fn(vp_cand[f]), fn(vp_ref[:, :, fold == f])) for f in range(FOLDS)]
        ex_auc[name] = {"mean": float(np.mean(per)), "per_fold": [float(a) for a in per]}
        print(f"  OOD AUROC {name:34s} {np.mean(per):.3f}  (folds "
              + ", ".join(f"{a:.3f}" for a in per) + ")")

    out = {"device": str(device), "folds": FOLDS, "seeds": SEEDS, "epochs": EPOCHS,
           "preregistration_commit": "0d4639d",
           "KF_2c": {"reference_flip": r_new, "accuracy": acc_new,
                     "max_abs_dP_vs_KF1": float(np.abs(vp_ref - vp_old).max()),
                     "flags_changed_vs_KF1": int((f_old != f_new).sum()),
                     "verdict": "PASS" if kf2c_ok else "FAIL"},
           "KF_2a": kf2a, "KF_2b": kf2b,
           "exploratory": {"uncertain_fraction": ex_unc, "ood_auroc": ex_auc}}
    p = config.RESEARCH_DIR / "kfold_candidates.json"
    p.write_text(json.dumps(out, indent=2, default=float))
    print(f"\nWrote {p}")


if __name__ == "__main__":
    main()
