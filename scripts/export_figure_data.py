"""Write the data behind the note's single figure, in the form AAS asks for.

AAS Journals ask for one archive per figure holding the plotted values as a delimited
table and a ReadMe that gives each file's format, its relation to the figure, and the units
(https://journals.aas.org/data-guide/). This writes, under research/figures/:

  fig1.csv          one row per plotted point (and the reference band)
  fig1_ReadMe.txt   description of the file, columns, units and provenance
  fig1_data.zip     both files, for upload with the Note

Values are read from the same outputs make_figure.py plots, with the same keys, so the
table and the figure cannot disagree.

Run after scripts/make_figure.py:  python -u scripts/export_figure_data.py
"""

from __future__ import annotations

import csv
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from r1 import config  # noqa: E402

RES = config.RESEARCH_DIR
OUT = RES / "figures"

COLUMNS = [
    ("point", "", "Label of the plotted point"),
    ("symbol", "", "filled_circle = whole cohort; open_square = restricted candidate subset; "
                   "band = shaded reference band"),
    ("n_sources", "", "Number of sources in the cohort or subset"),
    ("flip_rate", "%", "Percentage of sources whose ensemble-mean predicted class is not the "
                       "same across all eight dihedral views (rotations by multiples of 90 deg, "
                       "with and without a mirror)"),
    ("ci95_lo", "%", "Lower bound of the bootstrap 95% interval on flip_rate"),
    ("ci95_hi", "%", "Upper bound of the bootstrap 95% interval on flip_rate"),
    ("scored_by", "", "Which of the 25 cross-validated networks score each source"),
]


def main() -> None:
    lad = json.loads((RES / "kfold_ladder.json").read_text())
    fol = json.loads((RES / "kfold_candidates_followup.json").read_text())
    L, S = lad["ladder"], fol["subsets"]

    rows_in = [
        ("MiraBest train (in-fold)", "filled_circle", L["training (in-fold)"],
         "the four fold ensembles that trained on the source, averaged per source"),
        ("MiraBest held-out", "filled_circle", L["held-out reference"],
         "the one fold ensemble that did not train on the source"),
        ("blind FIRST candidates", "filled_circle", L["blind candidates"],
         "all five fold ensembles, averaged per source"),
        ("MiraBest uncertain", "filled_circle", L["uncertain"],
         "all five fold ensembles, averaged per source (never trained on)"),
        ("MiraBest hybrid", "filled_circle", L["hybrid"],
         "all five fold ensembles, averaged per source (never trained on)"),
        ("candidates: size-restricted (catalogue Maj)", "open_square",
         S["Maj size"]["flip_kfold"], "all five fold ensembles, averaged per source"),
        ("candidates: single-component (2.25 arcmin)", "open_square",
         S["single component 2.25'"]["flip_kfold"], "all five fold ensembles, averaged per source"),
        ("candidates: size-restricted (pixel extent)", "open_square",
         S["pixel size"]["flip_kfold"], "all five fold ensembles, averaged per source"),
        ("reference band (= MiraBest held-out)", "band", L["held-out reference"],
         "as MiraBest held-out"),
    ]
    rows = [{"point": p, "symbol": sym, "n_sources": d["n"],
             "flip_rate": f"{100 * d['rate']:.2f}", "ci95_lo": f"{100 * d['ci_lo']:.2f}",
             "ci95_hi": f"{100 * d['ci_hi']:.2f}", "scored_by": how}
            for p, sym, d, how in rows_in]

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "fig1.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=[c[0] for c in COLUMNS])
        w.writeheader()
        w.writerows(rows)

    col_lines = "\n".join(f"  {i + 1}. {name:<10} {unit or '-':<3} {desc}"
                          for i, (name, unit, desc) in enumerate(COLUMNS))
    readme = f"""Data behind Figure 1 of
"Label-Free Reliability Diagnostics for FR-I/FR-II Classification in Blind Radio Surveys"
(R. Kondekar, Research Notes of the AAS).

Files
  fig1.csv        Comma-separated values, UTF-8, one header line, {len(rows)} data rows.
                  Each row is one plotted point; the last row is the shaded reference band.
  fig1_ReadMe.txt This file.

Relation to the figure
  The figure plots flip_rate (y axis) with error bars ci95_lo to ci95_hi for each row.
  Rows with symbol filled_circle are the five cohorts along the x axis, in plotted order.
  Rows with symbol open_square are the restricted candidate subsets drawn to the right of
  the blind FIRST candidates. The band row is the shaded horizontal band, spanning
  ci95_lo to ci95_hi, with a dashed line at flip_rate.

Columns
{col_lines}

Method
  ResNet-18 networks trained with eight-fold dihedral augmentation, five-fold
  cross-validation over the 833 confident MiraBest sources (Porter & Scaife 2023), five
  seeds per fold, final-epoch weights. Each fold's five networks form an ensemble whose
  probability is averaged over seeds; a source flips if the ensemble's class differs
  between any two of the eight views. Where several fold ensembles score a source, its
  flip indicator is averaged over them before averaging over sources. Intervals are
  percentile bootstrap 95% intervals over sources (10,000 resamples, seed 0).
  Candidates are 1996 extended FIRST catalogue components (Becker et al. 1995;
  Helfand et al. 2015) imaged from 4.5 arcmin SkyView cutouts at 1.8 arcsec per pixel.

Software and provenance
  Python, PyTorch, NumPy. Values are taken from research/kfold_ladder.json and
  research/kfold_candidates_followup.json, written by scripts/kfold_ladder.py and
  scripts/kfold_candidates_followup.py; the figure is drawn by scripts/make_figure.py and
  this table by scripts/export_figure_data.py, in
  https://github.com/astrophile73/radio-astronomy-ml-morphology
  Archived code, model weights and cached predictions: doi:10.5281/zenodo.24497096

License
  CC-BY-4.0.
"""
    readme_path = OUT / "fig1_ReadMe.txt"
    readme_path.write_text(readme, encoding="utf-8")

    zip_path = OUT / "fig1_data.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(csv_path, csv_path.name)
        z.write(readme_path, readme_path.name)
    print(f"wrote {csv_path.name}, {readme_path.name}, {zip_path.name} in {OUT}")
    for r in rows:
        print(f"  {r['point']:<46} n={r['n_sources']:<5} {r['flip_rate']:>6}% "
              f"[{r['ci95_lo']}, {r['ci95_hi']}]")


if __name__ == "__main__":
    main()
