"""Referee cross-checks before submission (2026-12-12).

Three claims in the note had not been tested directly:

 A. The k-fold reference is comparable to the published ensemble. Seed disagreement on
    held-out MiraBest is 15.4% (published, n=104) vs 38.2% (k-fold, n=833), disjoint. Are
    the two model sets different, or is the test batch different? Compare both on the SAME
    104 test-batch sources.
 B. Dihedral instability is a *reliability* score: on labelled held-out data, are unstable
    sources more often misclassified?
 C. Dihedral instability adds information beyond the model's own confidence (the maximum
    softmax probability baseline): AUROC for separating blind candidates from held-out
    MiraBest, and flip rate within confidence bins.

These are exploratory checks run after the pre-registered tests; they are labelled so in
research/DECISIONS.md and are not used to change any pre-registered verdict.

Run:  python -u scripts/review_crosschecks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from r1 import config, data, diagnostics  # noqa: E402

VP = config.RESEARCH_DIR / "_view_probs"
KF = config.RESEARCH_DIR / "_kfold" / "kfold_view_probs.npy"
rng = np.random.default_rng(config.SEED)
NB = 4000


# ---------------------------------------------------------------- scores
def ens_view(vp):          # (8, n) ensemble mean per view
    return vp.mean(axis=1)


def p_identity(vp):        # ensemble mean, identity view only
    return vp[0].mean(axis=0)


def p_tta(vp):
    return vp.mean(axis=(0, 1))


def flip(vp):
    lab = ens_view(vp) > 0.5
    return lab.any(0) & ~lab.all(0)


def seed_dis(vp):
    lab = vp[0] > 0.5
    return lab.min(0) != lab.max(0)


SCORES = {   # higher = less reliable / more out-of-distribution
    "flip (binary)": lambda vp: flip(vp).astype(float),
    "view spread (std over 8 views)": lambda vp: ens_view(vp).std(axis=0),
    "confidence, identity view (MSP)": lambda vp: 0.5 - np.abs(p_identity(vp) - 0.5),
    "confidence, TTA mean": lambda vp: 0.5 - np.abs(p_tta(vp) - 0.5),
    "seed spread (std over 5 seeds)": lambda vp: vp[0].std(axis=0),
}


# ---------------------------------------------------------------- stats
def auroc(pos, neg):
    """Mann-Whitney AUROC with ties counted half."""
    x = np.concatenate([pos, neg])
    order = x.argsort(kind="mergesort")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[:len(pos)].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def auroc_ci(pos, neg):
    vals = [auroc(pos[rng.integers(0, len(pos), len(pos))],
                  neg[rng.integers(0, len(neg), len(neg))]) for _ in range(NB)]
    return auroc(pos, neg), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def rate(flags):
    r = diagnostics.rate_with_ci(np.asarray(flags, bool))
    return r["rate"], r["ci_lo"], r["ci_hi"], r["n"]


def fmt(r):
    return "%5.1f%% [%4.1f, %4.1f] n=%d" % (100 * r[0], 100 * r[1], 100 * r[2], r[3])


# ---------------------------------------------------------------- data
cand = np.load(VP / "candidates.npy")
pub_test = np.load(VP / "mirabest_confident_test.npy")
kf = np.load(KF)
conf = data.cohort("confident")
y_all = conf.true_label.values
is_test = (conf.split == "test").values
kf_test = kf[:, :, is_test]
y_test = y_all[is_test]

assert kf_test.shape[2] == pub_test.shape[2] == 104
assert np.array_equal(y_test, data.cohort("confident", splits=("test",)).true_label.values)

out = {}

# ================================================================ A
print("=" * 92)
print("A. Are the k-fold and published model sets comparable? Same 104 test-batch sources.")
print("=" * 92)
rowsA = {}
for name, fn in [("dihedral flip", flip), ("seed disagreement", seed_dis)]:
    a, b = rate(fn(pub_test)), rate(fn(kf_test))
    c = rate(fn(kf[:, :, ~is_test]))
    rowsA[name] = {"published_on_test104": a, "kfold_on_test104": b, "kfold_on_train729": c}
    print("  %-18s published: %s   k-fold: %s   k-fold on other 729: %s"
          % (name, fmt(a), fmt(b), fmt(c)))
acc_pub = ((p_tta(pub_test) > 0.5) == y_test).mean()
acc_kf = ((p_tta(kf_test) > 0.5) == y_test).mean()
print("  accuracy (TTA)     published: %.1f%%   k-fold: %.1f%%  (same 104)" % (100 * acc_pub, 100 * acc_kf))
indiv_pub = [((pub_test[0, s] > 0.5) == y_test).mean() for s in range(5)]
indiv_kf = [((kf_test[0, s] > 0.5) == y_test).mean() for s in range(5)]
print("  per-seed accuracy  published: %s" % ", ".join("%.0f" % (100 * v) for v in indiv_pub))
print("                     k-fold:    %s" % ", ".join("%.0f" % (100 * v) for v in indiv_kf))
out["A"] = {"rates": rowsA, "acc_tta_published": acc_pub, "acc_tta_kfold": acc_kf,
            "seed_acc_published": indiv_pub, "seed_acc_kfold": indiv_kf}

# ================================================================ B
print()
print("=" * 92)
print("B. Is dihedral instability a RELIABILITY score? Labelled k-fold held-out, n=833.")
print("=" * 92)
pred = p_tta(kf) > 0.5
correct = pred == y_all
f = flip(kf)
acc_stable = rate(correct[~f])
acc_unstable = rate(correct[f])
print("  accuracy, stable sources:   %s" % fmt(acc_stable))
print("  accuracy, unstable sources: %s" % fmt(acc_unstable))
err = ~correct
print("  share of all errors carried by the %.1f%% of sources that flip: %.0f%%"
      % (100 * f.mean(), 100 * (err & f).sum() / max(err.sum(), 1)))
print("\n  AUROC for predicting a MISCLASSIFICATION (0.5 = useless):")
out["B"] = {"acc_stable": acc_stable, "acc_unstable": acc_unstable,
            "error_share_flipping": float((err & f).sum() / max(err.sum(), 1)),
            "misclassification_auroc": {}}
for name, fn in SCORES.items():
    s = fn(kf)
    a = auroc_ci(s[err], s[~err])
    out["B"]["misclassification_auroc"][name] = a
    print("    %-34s %.3f [%.3f, %.3f]" % (name, *a))

# ================================================================ C
print()
print("=" * 92)
print("C. Does instability add information beyond the model's own confidence?")
print("=" * 92)
print("  AUROC for separating blind candidates (n=1996) from held-out MiraBest:")
print("  %-34s %-24s %-24s" % ("score", "vs published test (n=104)", "vs k-fold (n=833)"))
out["C"] = {"ood_auroc": {}}
for name, fn in SCORES.items():
    sc = fn(cand)
    a1 = auroc_ci(sc, fn(pub_test))
    a2 = auroc_ci(sc, fn(kf))
    out["C"]["ood_auroc"][name] = {"vs_published_test": a1, "vs_kfold": a2}
    print("  %-34s %.3f [%.3f, %.3f]    %.3f [%.3f, %.3f]" % (name, *a1, *a2))

print("\n  Flip rate within bins of identity-view confidence |P - 0.5|:")
print("  (if instability only re-expresses low confidence, candidates and reference match per bin)")
edges = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5001]
cc, kc = np.abs(p_identity(cand) - 0.5), np.abs(p_identity(kf) - 0.5)
fc, fk = flip(cand), flip(kf)
out["C"]["flip_by_confidence_bin"] = []
for lo, hi in zip(edges[:-1], edges[1:]):
    mc, mk = (cc >= lo) & (cc < hi), (kc >= lo) & (kc < hi)
    rc = rate(fc[mc]) if mc.sum() else (np.nan, np.nan, np.nan, 0)
    rk = rate(fk[mk]) if mk.sum() else (np.nan, np.nan, np.nan, 0)
    out["C"]["flip_by_confidence_bin"].append({"bin": [lo, hi], "candidates": rc, "kfold": rk})
    print("    |P-0.5| in [%.1f, %.1f)   candidates %s    k-fold %s" % (lo, min(hi, .5), fmt(rc), fmt(rk)))

share_c = (cc < 0.4).mean()
share_k = (kc < 0.4).mean()
print("\n  share with |P-0.5| < 0.4:  candidates %.1f%%   k-fold %.1f%%" % (100 * share_c, 100 * share_k))

p = config.RESEARCH_DIR / "review_crosschecks.json"
p.write_text(json.dumps(out, indent=2, default=float))
print("\nWrote", p)
