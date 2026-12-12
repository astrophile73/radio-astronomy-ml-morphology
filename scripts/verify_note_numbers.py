"""Check every number in the Research Note against the recorded outputs.

The note, the Zenodo deposit and this repository have to agree. This script reads each
number from the files the analysis scripts wrote, formats it the way the note writes it,
and looks for it in the note. The abstract and the body are checked separately, so a
number that is right in one but stale in the other is caught. Where the note makes a
qualitative claim ("at fixed confidence, candidates flip no more often", "a third", "six
points"), the claim is tested against the data.

Sources, all under research/:
  kfold_candidates.json           KF-2a/b/c: flip and seed rates, held-out accuracy
  kfold_candidates_followup.json  per-fold gaps, misclassification AUROC, H3 subsets
  kfold_ladder.json               cohort ladder, median confidence, flip by confidence bin
  kfold_reference.json            KF-1 (first k-fold run), for the seed-baseline shift
  gate1_paired_pipeline.json      native vs pipeline-rendered labels
  gate4b_h3_pixel_size.json       fraction of candidates inside MiraBest's extent range
  _structure_stats.npz            pixel extents (medians in arcsec)
  _kfold/kfold2_ref_view_probs.npy  held-out accuracy interval (bootstrap, as the note says)

Run:  python -u scripts/verify_note_numbers.py [path/to/note.tex]
Default note: paper/sample701.tex. Exit code 1 if any check fails.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from r1 import config  # noqa: E402

RES = config.RESEARCH_DIR
ROOT = config.REPO_ROOT
DEFAULT_NOTE = ROOT / "paper" / "sample701.tex"

# Pre-specified in research/DECISIONS.md ("KF-2 pre-specification", commit 0d4639d).
# They are restated here only to test the note's wording; they are not tuned.
PRESPEC_GAP_PP = 10.0
PRESPEC_SEED_CEILING = 0.15

WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def p1(x):
    """Fraction -> percentage with one decimal, as the note writes it."""
    return f"{100 * x:.1f}"


def p0(x):
    return f"{100 * x:.0f}"


def pci(rate, lo, hi):
    """'26.0\\% (24.8--27.3\\%)'."""
    return f"{p1(rate)}\\% ({p1(lo)}--{p1(hi)}\\%)"


def strip_tex(tex: str) -> tuple[str, str]:
    """Return (abstract, body) with comments removed and whitespace collapsed."""
    lines = [re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.splitlines()]
    tex = re.sub(r"\s+", " ", " ".join(lines))
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex)
    if not m:
        raise SystemExit("No abstract environment found in the note.")
    abstract = m.group(1)
    body = tex[m.end():]
    body = body.split("\\begin{thebibliography}")[0]
    return abstract, body


def has(text: str, s: str) -> bool:
    """`s` occurs in `text`, not as part of a longer number (26.0 must not match 126.05)."""
    pat = r"(?<![\d.])" + re.escape(s) + r"(?!\d|\.\d)"
    return re.search(pat, text) is not None


def git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-c", f"safe.directory={ROOT}", *args], cwd=ROOT,
                          capture_output=True, text=True)


def heldout_accuracy_ci():
    """Bootstrap 95% interval on held-out accuracy, from the cached KF-2 predictions."""
    from r1 import data, diagnostics, models  # imports torch; only needed here
    vr = np.load(RES / "_kfold" / "kfold2_ref_view_probs.npy")
    y = data.cohort("confident").true_label.values.astype(int)
    correct = ((models.tta_mean(vr) > 0.5).astype(int) == y).astype(float)
    return float(correct.mean()), *diagnostics.bootstrap_ci(correct)


def main() -> None:
    note_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_NOTE
    if not note_path.exists():
        print("The manuscript is not in this repository while it is in preparation.")
        print(f"Put it at {DEFAULT_NOTE.relative_to(ROOT)} (or pass its path) to run this check.")
        print("Every number it would check is recorded in research/RESULTS.md.")
        sys.exit(0)
    abstract, body = strip_tex(note_path.read_text(encoding="utf-8"))

    names = {"kf2": "kfold_candidates.json", "fu": "kfold_candidates_followup.json",
             "lad": "kfold_ladder.json", "kf1": "kfold_reference.json",
             "g1": "gate1_paired_pipeline.json", "g4b": "gate4b_h3_pixel_size.json"}
    J = {k: load(v) for k, v in names.items()}
    missing = [names[k] for k, v in J.items() if v is None]
    for extra in ["_structure_stats.npz", "_kfold/kfold2_ref_view_probs.npy"]:
        if not (RES / extra).exists():
            missing.append(extra)
    if missing:
        print("MISSING outputs: %s - run the scripts first" % ", ".join(missing))
        sys.exit(1)
    kf2, fu, lad, kf1, g1, g4b = (J[k] for k in ["kf2", "fu", "lad", "kf1", "g1", "g4b"])

    checks: list[tuple[str, str, str, str, bool]] = []
    warnings: list[str] = []

    def text(label, where, s, source):
        """The note states `s` verbatim in the abstract and/or body."""
        for w in where.split("+"):
            checks.append((label, w, s, source, has(abstract if w == "abstract" else body, s)))

    def true(label, cond, detail, source):
        """A qualitative statement in the note is borne out by the data."""
        checks.append((label, "claim", detail, source, bool(cond)))

    # ---- sample and pipeline -------------------------------------------------------------
    n_cand = fu["subsets"]["unrestricted"]["flip_kfold"]["n"]
    n_ref = kf2["KF_2a"]["reference"]["n"]
    text("candidate count", "abstract+body", str(n_cand), names["fu"])
    text("held-out count", "body", str(n_ref), names["kf2"])
    text("pipeline rendering changes labels", "body",
         f"changes {p0(1 - g1['held_out']['agreement'])}\\% of predicted labels", names["g1"])

    acc, acc_lo, acc_hi = heldout_accuracy_ci()
    true("accuracy from cache = KF-2c", abs(acc - kf2["KF_2c"]["accuracy"]) < 1e-9,
         f"{p1(acc)}% recomputed", "kfold2_ref_view_probs.npy")
    text("held-out accuracy (bootstrap)", "body",
         f"held-out accuracy {p1(acc)}\\%, {p1(acc_lo)}--{p1(acc_hi)}\\%",
         "kfold2_ref_view_probs.npy")

    # ---- H1: extent ----------------------------------------------------------------------
    st = np.load(RES / "_structure_stats.npz")
    px = config.FIRST_PIXEL_SCALE_ARCSEC
    med_c = float(np.median(st["candidates__largest_component_extent_px"])) * px
    med_r = float(np.median(st["mirabest_confident_test__largest_component_extent_px"])) * px
    text("median candidate extent", "body", f"${med_c:.1f}''$", "_structure_stats.npz")
    text("median MiraBest extent", "body", f"${med_r:.1f}''$", "_structure_stats.npz")
    fin = g4b["frac_candidates_inside"]
    text("inside MiraBest extent range", "body", pci(fin["rate"], fin["ci_lo"], fin["ci_hi"]),
         names["g4b"])
    text("inside extent range (rounded)", "abstract", f"only {p0(fin['rate'])}\\%", names["g4b"])

    # ---- H2: the like-for-like instability gap (KF-2a) -----------------------------------
    a = kf2["KF_2a"]
    c, r = a["candidates"], a["reference"]
    text("candidate flip rate", "body", pci(c["rate"], c["ci_lo"], c["ci_hi"]), names["kf2"])
    text("reference flip rate", "body", pci(r["rate"], r["ci_lo"], r["ci_hi"]), names["kf2"])
    text("candidate flip rate", "abstract", f"{p1(c['rate'])}\\% of candidates", names["kf2"])
    text("reference flip rate", "abstract", f"{p1(r['rate'])}\\% of held-out", names["kf2"])
    text("gap", "body", f"gap of {a['gap_pp']:.1f} points", names["kf2"])
    text("pre-specified threshold", "body", f"the {PRESPEC_GAP_PP:.0f} we required",
         "DECISIONS.md (KF-2)")
    true("KF-2a passes as pre-specified",
         a["verdict"] == "PASS" and a["gap_pp"] >= PRESPEC_GAP_PP and a["cis_disjoint"],
         f"gap {a['gap_pp']:.1f} pp, CIs disjoint={a['cis_disjoint']}", names["kf2"])
    true("KF-2c reproducibility passed", kf2["KF_2c"]["verdict"] == "PASS",
         "re-run reference inside KF-1 interval", names["kf2"])

    gaps = [100 * (f["flip_cand"]["rate"] - f["flip_ref"]["rate"]) for f in fu["per_fold"]]
    text("per-fold gap range", "body", f"({min(gaps):.1f}--{max(gaps):.1f} points)", names["fu"])

    unc, cl = lad["ladder"]["uncertain"], lad["ladder"]["blind candidates"]
    true("'flip as often as the uncertain class'",
         unc["ci_lo"] <= cl["ci_hi"] and cl["ci_lo"] <= unc["ci_hi"],
         f"cand {p1(cl['rate'])}% [{p1(cl['ci_lo'])},{p1(cl['ci_hi'])}] vs uncertain "
         f"{p1(unc['rate'])}% [{p1(unc['ci_lo'])},{p1(unc['ci_hi'])}] overlap", names["lad"])
    mc = lad["median_confidence"]
    text("median confidence", "body",
         f"{mc['candidates']['median']:.2f} against {mc['reference']['median']:.2f}", names["lad"])

    # ---- H3: selection cuts --------------------------------------------------------------
    sub = fu["subsets"]
    pix, maj, iso = sub["pixel size"], sub["Maj size"], sub["single component 2.25'"]
    text("extent-range cut", "body", f"flip rate at {p1(pix['flip_kfold']['rate'])}\\%",
         names["fu"])
    if p1(pix["flip_kfold"]["rate"]) != p1(maj["flip_kfold"]["rate"]):
        warnings.append("pixel-size and catalogued-size cuts now differ "
                        f"({p1(pix['flip_kfold']['rate'])}% vs {p1(maj['flip_kfold']['rate'])}%); "
                        "say which one the note means.")
    text("isolation cut", "body", f"gives {p1(iso['flip_kfold']['rate'])}\\%", names["fu"])
    ratio = iso["flip_kfold"]["rate"] / r["rate"]
    true("'nearly twice the reference'", 1.6 <= ratio < 2.0, f"ratio {ratio:.2f}", names["fu"])
    both_maj = sub["Maj size & single"]["flip_kfold"]["n"]
    both_pix = sub["pixel size & single"]["flip_kfold"]["n"]
    lo_n, hi_n = sorted([both_pix, both_maj])
    text("sources under isolation + a size cut", "body", f"{lo_n}--{hi_n} sources", names["fu"])

    # ---- diagnostics ---------------------------------------------------------------------
    bins = lad["flip_by_confidence"]
    worse = [b["bin"] for b in bins if b["candidates"]["rate"] > b["reference"]["rate"]]
    true("'at fixed confidence, candidates flip no more often'", not worse,
         "candidate <= reference in every bin" if not worse else f"exceeds in bins {worse}",
         names["lad"])
    st_, un_ = fu["acc_stable"], fu["acc_unstable"]
    true("stable + unstable = held-out", st_["n"] + un_["n"] == n_ref,
         f"{st_['n']} + {un_['n']}", names["fu"])
    text("accuracy unstable vs stable", "body",
         f"{p1(un_['rate'])}\\% of the time against {p1(st_['rate'])}\\%", names["fu"])

    au = fu["misclassification_auroc"]
    tta, view = au["confidence, TTA mean"], au["view spread (std over 8 views)"]
    seed, flip = au["seed spread (std over 5 seeds)"], au["flip (binary)"]
    text("AUROC, confidence", "body", f"AUROC {tta[0]:.2f}, {tta[1]:.2f}--{tta[2]:.2f}",
         names["fu"])
    text("AUROC, confidence", "abstract", f"AUROC {tta[0]:.2f}", names["fu"])
    text("AUROC, view spread", "body", f"views ({view[0]:.2f})", names["fu"])
    text("AUROC, seed spread", "body", f"seeds ({seed[0]:.2f})", names["fu"])
    text("AUROC, binary flip", "body", f"worst ({flip[0]:.2f})", names["fu"])
    text("AUROC, binary flip", "abstract", f"({flip[0]:.2f})", names["fu"])
    ranked = sorted(au, key=lambda k: au[k][0], reverse=True)
    true("confidence ranks first, binary flip last",
         ranked[-1] == "flip (binary)" and ranked[0] == "confidence, TTA mean",
         " > ".join(ranked), names["fu"])

    b = kf2["KF_2b"]
    text("seed disagreement", "body",
         f"({p0(b['candidates']['rate'])}\\% against {p0(b['reference']['rate'])}\\%)",
         names["kf2"])
    true("'flags a third of held-out sources'", abs(b["reference"]["rate"] - 1 / 3) < 0.03,
         f"{p1(b['reference']['rate'])}%", names["kf2"])
    true("seed reference above the ceiling", b["reference"]["rate"] > PRESPEC_SEED_CEILING,
         f"{p1(b['reference']['rate'])}% > {PRESPEC_SEED_CEILING:.0%}", names["kf2"])
    text("pre-specified ceiling", "body", f"{PRESPEC_SEED_CEILING * 100:.0f}\\% ceiling",
         "DECISIONS.md (P1-4)")
    shift = round(100 * abs(kf1["reference"]["seed_disagree"]["rate"] - b["reference"]["rate"]))
    text("seed baseline shift between runs", "body", f"by {WORDS.get(shift, str(shift))} points",
         f"{names['kf1']} vs {names['kf2']}")

    # ---- provenance ----------------------------------------------------------------------
    pre = kf2.get("preregistration_commit")
    first = git("log", "--diff-filter=A", "--format=%h", "--", "research/kfold_candidates.json")
    first = first.stdout.split()[-1] if first.returncode == 0 and first.stdout.split() else None
    if pre and first:
        anc = git("merge-base", "--is-ancestor", pre, first).returncode == 0 and pre != first
        true("KF-2 criteria committed before its results", anc,
             f"{pre} precedes {first}", "git history")
    else:
        warnings.append("could not check the KF-2 pre-registration commit against git history.")

    fig_note = note_path.parent / "fig1_flip_rate_ladder.pdf"
    fig_repo = RES / "figures" / "fig1_flip_rate_ladder.pdf"
    if fig_note.exists() and fig_repo.exists():
        true("note's figure = regenerated figure", fig_note.read_bytes() == fig_repo.read_bytes(),
             "byte-identical", "research/figures/")
        newest = max((RES / names[k]).stat().st_mtime for k in ["lad", "fu"])
        true("figure newer than its inputs", fig_repo.stat().st_mtime >= newest,
             "make_figure.py run after the ladder/follow-up outputs", "research/figures/")
    else:
        warnings.append("figure file not found next to the note or in research/figures/.")

    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    doi = re.search(r'^doi:\s*"?([^"\s]+)', cff, re.M)
    if doi:
        text("archive DOI = CITATION.cff concept DOI", "body", doi.group(1), "CITATION.cff")

    # ---- report --------------------------------------------------------------------------
    rel = note_path.relative_to(ROOT) if note_path.is_relative_to(ROOT) else note_path
    print(f"Checking {rel} against research/ outputs\n")
    print("%-42s %-8s %-44s %s" % ("check", "where", "expected", "result"))
    print("-" * 104)
    for label, where, val, src, ok in checks:
        print("%-42s %-8s %-44s %s" % (label[:42], where, val[:44], "ok" if ok else "FAIL"))
    bad = [c for c in checks if not c[4]]
    print(f"\n{len(checks) - len(bad)} of {len(checks)} checks pass.")
    if warnings:
        print("\nNotes (not failures):")
        for w in warnings:
            print("  - " + w)
    if bad:
        print("\nFailed. Either the note is out of date, it rounds or words the number")
        print("differently, or the analysis has been re-run:")
        for label, where, val, src, _ in bad:
            print(f"  {label} [{where}]: expected {val} (from {src})")
        sys.exit(1)
    print("\nEvery checked number in the note matches the recorded output.")


if __name__ == "__main__":
    main()
