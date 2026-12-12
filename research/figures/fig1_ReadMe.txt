Data behind Figure 1 of
"Label-Free Reliability Diagnostics for FR-I/FR-II Classification in Blind Radio Surveys"
(R. Kondekar, Research Notes of the AAS).

Files
  fig1.csv        Comma-separated values, UTF-8, one header line, 9 data rows.
                  Each row is one plotted point; the last row is the shaded reference band.
  fig1_ReadMe.txt This file.

Relation to the figure
  The figure plots flip_rate (y axis) with error bars ci95_lo to ci95_hi for each row.
  Rows with symbol filled_circle are the five cohorts along the x axis, in plotted order.
  Rows with symbol open_square are the restricted candidate subsets drawn to the right of
  the blind FIRST candidates. The band row is the shaded horizontal band, spanning
  ci95_lo to ci95_hi, with a dashed line at flip_rate.

Columns
  1. point      -   Label of the plotted point
  2. symbol     -   filled_circle = whole cohort; open_square = restricted candidate subset; band = shaded reference band
  3. n_sources  -   Number of sources in the cohort or subset
  4. flip_rate  %   Percentage of sources whose ensemble-mean predicted class is not the same across all eight dihedral views (rotations by multiples of 90 deg, with and without a mirror)
  5. ci95_lo    %   Lower bound of the bootstrap 95% interval on flip_rate
  6. ci95_hi    %   Upper bound of the bootstrap 95% interval on flip_rate
  7. scored_by  -   Which of the 25 cross-validated networks score each source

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
