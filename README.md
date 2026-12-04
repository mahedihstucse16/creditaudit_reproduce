# credaudit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24843099.svg)](https://doi.org/10.5281/zenodo.24843099)


Code and data for the paper "Auditing machine-learning evaluation pipelines for resampling leakage from data, code and published results" (M. M. Hassan, A. H. M. S. Sadi, M. H. Jamil, A. A. Rian, A. Hossen, M. S. Sayeed).

An audit battery for machine-learning evaluation pipelines. Nine checks detect the
commonest errors that inflate reported performance on imbalanced tabular data, from
whichever artefact is available: the data, the train/test partitions, a fitted pipeline,
its source code, a published results table, or the experimental design.

| check | artefact | finds |
|---|---|---|
| D1 | dataset | a label that is a rule of the features |
| D2 | partitions | evaluation rows copied from training |
| D2b | partitions | evaluation rows interpolated from training rows (SMOTE, ADASYN, ...) |
| D3 | fitted estimator | a resampler outside the pipeline |
| D3s | script or notebook | resampled or pre-fitted data reaching a split |
| D4 | dataset | the trivial baseline a model must beat |
| D5 | results table | a balanced evaluation partition, from accuracy and kappa alone |
| D6 | design | a set of significance tests that cannot reach significance |
| D7 | several datasets | transfer claimed between disjoint schemas |

## Install and try

    pip install .
    python examples/quickstart.py
    credaudit path/to/notebook.ipynb        # D3s from the command line

## Reproduce the article

**Evaluation (Section 4, and the shared-seed analysis in Section 6.1).** Open
`notebooks/reproduce_mlwa.ipynb` in Google Colab and choose *Run all*. It downloads this
archive from Zenodo, pins the environment of `requirements.txt`, reruns every experiment and
compares each headline number with the archived results in `results/results_s2`. A quick run
(about 15 minutes) repeats the first replicates of each experiment with the article's seeds,
and every value it computes is checked against its archived twin; a full run (2-3 hours)
repeats them all. From the command line:

    cd experiments
    export S2_DATA_DIR=../data CREDIT_DATA_DIR=../data   # with the two Kaggle files added
    python s2_d3s_bench.py && python s2_d5sim.py && python s2_d5robust.py && python s2_eval.py
    S2_D1_ORIGINAL=1 python s2_failure.py F1 && python s2_failure.py && python s2_failure_post.py
    python s2_patterns.py && python s2_dupfa.py && python s2_tau_scale.py && python s2_seedcheck.py
    python s2_precision.py && python s2_d1sens.py      # added in revision: Table 8 and Appendix C

**Case study (Section 5) and supplement.** The published values are in `results/results_v2`
(with the run's own report, `REPORT.md`, and method notes) and are mapped onto the manuscript
by `experiments/adapt_v2.py`. `notebooks/reproduce_case_study.ipynb` reproduces an earlier
version of this analysis; its leakage figures differ from the article's (for example 15.5 rather
than 11.7 points on DHL-614), because the article uses the revised analysis recorded in
`results/results_v2/methods_details.md`.

**Manuscript.** `python manuscript/build.py --pdf` rebuilds the article from the result files.

## Data

See `data/DATASETS.md` for the source, licence and SHA-256 checksum of every dataset.
Datasets whose licence permits it are included in `data/`; the others are retrieved from
their sources and verified against the recorded checksums.

## Licence

Code, notebooks and figures: MIT (`LICENSE`). Datasets: their own terms (`data/DATASETS.md`).

## Head-to-head tool comparison

Reported in the article (Results, and Supplementary Note "Comparison with published tools").

- **Deepchecks.** `notebooks/deepchecks_only.ipynb` runs Deepchecks 0.19.1 `TrainTestSamplesMix`
  and the copy and interpolation tests on the 800 planted-leak partitions, in Google Colab, in
  about a minute. Deepchecks 0.19.1 still refers to NumPy aliases removed in NumPy 2.0
  (`np.Inf`, `np.NaN`, `np.NINF`); the notebook restores them under their old names, with the
  same values, before the run. Results: `results/results_s2/deepchecks_rows.csv` and
  `deepchecks_meta.json`.
- **mlscorecheck.** `experiments/run_toolcmp_tables.py` runs mlscorecheck 1.0.3 (on accuracy
  and kappa, and on accuracy, sensitivity and specificity) and the table test on the same
  partitions. Results: `results/results_s2/toolcmp_tables.json` and `toolcmp_tables_runs.csv`.
- `notebooks/tool_comparison.ipynb` runs everything at once, including the static analyser of
  Yang et al. (2022). It trains six models per partition and takes many hours on free Colab;
  the analyser comparison is not part of the article.
