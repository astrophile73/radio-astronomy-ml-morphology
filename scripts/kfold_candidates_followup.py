"""KF-2 follow-ups (EXPLORATORY, run after KF-2; none is a pre-specified test).

1. Per-fold gaps: each fold's 5-seed ensemble on the candidates against the same ensemble on
   its own held-out sources. The KF-2 bootstrap resamples candidates only, so it does not
   carry the variation between independently trained ensembles; this shows that variation.
2. Misclassification AUROC on the KF-2 re-run reference (check B of review_crosschecks.py
   used the cached KF-1 tensor; the re-run is not bit-identical, so the note's numbers are
   taken from the tensor that also scores the candidates).
3. H3 subsets re-scored with the KF-2 models.

H3's verdict (selection does not restore stability) was decided on the published ensemble.
This re-scores the same subsets with the 25 k-fold models that give the reference, on two
measures: the dihedral flip rate, and the fraction in the uncertain band 0.05 < P_tta < 0.95
(the band defined in r1/diagnostics.py before any of this work, not a threshold chosen now).
Candidate rates are averaged over the five fold ensembles, as in KF-2.

Run after scripts/kfold_candidates.py:  python -u scripts/kfold_candidates_followup.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from r1 import config, data, diagnostics, models  # noqa: E402
from kfold_candidates import SCORES, auroc  # noqa: E402

KF = config.RESEARCH_DIR / "_kfold"


def boot_mean_ci(x, nb=10_000, seed=config.SEED):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(nb, len(x)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fold_avg(flags):           # (5, n) -> rate, ci
    per = flags.mean(axis=0)
    lo, hi = boot_mean_ci(per)
    return {"n": int(flags.shape[1]), "rate": float(per.mean()), "ci_lo": lo, "ci_hi": hi}


def main() -> None:
    cand = data.clean_candidates().reset_index(drop=True)
    names = data.candidate_names()["FIRST"].tolist()
    assert list(cand.FIRST.values) == names
    cf = pd.read_csv(config.RESEARCH_DIR / "candidate_component_flags.csv")
    assert list(cf.FIRST.values) == names
    single = ~cf["has_neighbour_2p25arcmin"].values.astype(bool)

    conf = data.cohort("confident")
    lo, hi = np.percentile(conf.size_arcsec.values, [10, 90])
    maj_ok = (cand.Maj.values >= lo) & (cand.Maj.values <= hi)

    st = np.load(config.RESEARCH_DIR / "_structure_stats.npz")
    ext_c = st["candidates__largest_component_extent_px"] if \
        "candidates__largest_component_extent_px" in st else None
    if ext_c is None:
        raise RuntimeError(f"structure cache keys: {list(st.keys())}")
    ext_t = st["mirabest_confident_test__largest_component_extent_px"]
    plo, phi = np.percentile(ext_t, [10, 90])
    pix_ok = (ext_c >= plo) & (ext_c <= phi)

    subsets = {"unrestricted": np.ones(len(cand), bool), "Maj size": maj_ok,
               "pixel size": pix_ok, "single component 2.25'": single,
               "Maj size & single": maj_ok & single, "pixel size & single": pix_ok & single}

    vc = np.load(KF / "kfold2_cand_view_probs.npy")      # (5, 8, 5, n)
    vr = np.load(KF / "kfold2_ref_view_probs.npy")       # (8, 5, 833)
    vpub = np.load(config.RESEARCH_DIR / "_view_probs" / "candidates.npy")

    flip_k = np.stack([diagnostics.dihedral_flip_flags(vc[f]) for f in range(5)])
    band_k = np.stack([diagnostics.in_uncertain_band(vc[f]) for f in range(5)])
    ref = {"flip": diagnostics.rate_with_ci(diagnostics.dihedral_flip_flags(vr)),
           "band": diagnostics.rate_with_ci(diagnostics.in_uncertain_band(vr))}
    print("reference (k-fold re-run, n=833): flip "
          f"{100*ref['flip']['rate']:.1f}% [{100*ref['flip']['ci_lo']:.1f}, "
          f"{100*ref['flip']['ci_hi']:.1f}]   0.05<P<0.95 {100*ref['band']['rate']:.1f}% "
          f"[{100*ref['band']['ci_lo']:.1f}, {100*ref['band']['ci_hi']:.1f}]\n")

    out = {"reference": ref, "subsets": {}, "per_fold": [], "misclassification_auroc": {}}

    # 1. per-fold gaps
    fold = np.load(KF / "fold_assignment.npy")
    print("per-fold: candidates vs the same ensemble's own held-out sources")
    for f in range(5):
        rr = diagnostics.rate_with_ci(diagnostics.dihedral_flip_flags(vr[:, :, fold == f]))
        cc = diagnostics.rate_with_ci(diagnostics.dihedral_flip_flags(vc[f]))
        rs = diagnostics.seed_disagreement_flags(vr[:, :, fold == f]).mean()
        cs = diagnostics.seed_disagreement_flags(vc[f]).mean()
        out["per_fold"].append({"flip_ref": rr, "flip_cand": cc, "seed_ref": float(rs),
                                "seed_cand": float(cs)})
        print(f"  fold {f}: flip cand {100*cc['rate']:5.1f}% vs ref {100*rr['rate']:5.1f}% "
              f"[{100*rr['ci_lo']:4.1f},{100*rr['ci_hi']:5.1f}] (n={rr['n']})  gap "
              f"{100*(cc['rate']-rr['rate']):+5.1f} pp | seed cand {100*cs:5.1f}% vs ref "
              f"{100*rs:5.1f}%")

    # 2. misclassification AUROC on the re-run reference, with bootstrap CIs
    y = data.cohort("confident").true_label.values.astype(int)
    wrong = (models.tta_mean(vr) > 0.5).astype(int) != y
    unstable = diagnostics.dihedral_flip_flags(vr)
    out["acc_stable"] = diagnostics.rate_with_ci(~wrong[~unstable])
    out["acc_unstable"] = diagnostics.rate_with_ci(~wrong[unstable])
    out["error_share_unstable"] = float(unstable[wrong].mean())
    print(f"\naccuracy stable {100*out['acc_stable']['rate']:.1f}% "
          f"[{100*out['acc_stable']['ci_lo']:.1f},{100*out['acc_stable']['ci_hi']:.1f}] "
          f"(n={out['acc_stable']['n']}), unstable {100*out['acc_unstable']['rate']:.1f}% "
          f"[{100*out['acc_unstable']['ci_lo']:.1f},{100*out['acc_unstable']['ci_hi']:.1f}] "
          f"(n={out['acc_unstable']['n']}); errors {int(wrong.sum())}, "
          f"{100*out['error_share_unstable']:.0f}% of them unstable")
    rng = np.random.default_rng(config.SEED)
    for name, fn in SCORES.items():
        s = fn(vr)
        a = auroc(s[wrong], s[~wrong])
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(y), len(y))
            w = wrong[i]
            if w.any() and (~w).any():
                bs.append(auroc(s[i][w], s[i][~w]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out["misclassification_auroc"][name] = [float(a), float(lo), float(hi)]
        print(f"  misclassification AUROC {name:34s} {a:.3f} [{lo:.3f}, {hi:.3f}]")
    print()
    print(f"{'subset':24s} {'n':>5s}  {'flip, k-fold':22s} {'band, k-fold':22s} "
          f"{'band, published':22s}")
    for name, m in subsets.items():
        fk = fold_avg(flip_k[:, m])
        bk = fold_avg(band_k[:, m])
        bp = diagnostics.rate_with_ci(diagnostics.in_uncertain_band(vpub[:, :, m]))
        out["subsets"][name] = {"flip_kfold": fk, "band_kfold": bk, "band_published": bp}
        f = lambda r: f"{100*r['rate']:5.1f} [{100*r['ci_lo']:4.1f},{100*r['ci_hi']:5.1f}]"
        print(f"{name:24s} {int(m.sum()):5d}  {f(fk):22s} {f(bk):22s} {f(bp):22s}")

    p = config.RESEARCH_DIR / "kfold_candidates_followup.json"
    p.write_text(json.dumps(out, indent=2, default=float))
    print(f"\nWrote {p}")


if __name__ == "__main__":
    main()
