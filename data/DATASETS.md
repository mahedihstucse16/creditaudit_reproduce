# Dataset manifest

The three credit datasets of the case study are listed here; Breast Cancer Wisconsin
(WDBC-569) is loaded from scikit-learn (`sklearn.datasets.load_breast_cancer`) and needs no file.
This file records, for each one, where it comes from, the terms
under which it is distributed, whether this package redistributes it, and the SHA-256
checksum that the notebook verifies before any quantity is computed.

A checksum mismatch is a hard stop: the notebook refuses to continue, because a number
computed from a different file is not a failed reproduction, it is a different experiment.

| name in the article | file | rows | redistributed here |
|---|---|---|---|
| GC-1000 | `data/credit.csv` | 1,000 | yes |
| DHL-614 | `data/loan_sanction_train.csv` | 614 | no — fetch from the source below |
| LAR-24K | `data/loan_data.csv` | 24,000 | no — fetch from the source below |

## GC-1000 — Statlog (German Credit Data)

- Source: UCI Machine Learning Repository, dataset 144.
- DOI: `10.24432/C5NC77`
- URL: https://archive.ics.uci.edu/dataset/144 (accessed 26 October 2026)
- Creator: H. Hofmann, Universität Hamburg, 1994.
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).
- Redistribution: permitted with attribution, which this file provides. The copy in
  `data/` is the `german.data` numeric variant with a header row added and no other change.

## DHL-614 — Dream Housing Finance loan prediction

- Source: rishikeshkonapure, *Home loan approval*, Kaggle (no date shown),
  https://www.kaggle.com/datasets/rishikeshkonapure/home-loan-approval (accessed 28 November 2026),
  files `loan_sanction_train.csv` and `loan_sanction_test.csv`.
  Originally distributed by Analytics Vidhya as the Loan Prediction practice problem.
- File: `loan_sanction_train.csv` (614 rows, 13 columns).
- Licence: **not stated**.
- Redistribution: **not** performed here, because no licence grants it. Download the file from
  the source above; `notebooks/reproduce_mlwa.ipynb` prompts for it and verifies its checksum.
- The same table also circulates as `train_u6lujuX_CVtuZ9i.csv`, the name the experiment
  scripts read. The two copies are identical in content and differ only in a final newline, so
  each has its own checksum (both below); the notebook accepts either.
- The companion 367-row file (`loan_sanction_test.csv`) is an unlabelled submission template
  and is not used.

## LAR-24K — synthetic loan-approval dataset

- Source: A. Mishra, *Loan approval datasets for prediction*, Kaggle, 2024,
  https://www.kaggle.com/datasets/abhishekmishra08/loan-approval-datasets (accessed 15 November 2026).
- Licence: **not stated** on the page.
- Redistribution: **not** performed here, because no licence grants it. Download `loan_data.csv`
  from the source above and place it in `data/`; the notebook verifies the checksum below.
- This dataset is used as a positive control, not as a credit benchmark: its labels are a
  deterministic four-term rule, recovered in closed form in Section 5.1 of the article.

## Checksums

    credit.csv                    48fe001d50902a16dbd474b255e43bf8857b9c340cf071bc9c78a6305605691a
    loan_sanction_train.csv       d3bb9a21e11492e9e036c9744ced577d495ea88d3ba89d7401d137f9936d0e3f
    train_u6lujuX_CVtuZ9i.csv     8c2cc67a13279ec746b15f76f14e8503154274ef7f221d2437033b4407c80ca8
    loan_data.csv                 f818e574f6a7e4ce3101a5c1ba8ebf404d768d681169e9985b5e45a7565ea97c

`data/SHA256SUMS` carries all three in `sha256sum -c` format. Verify with:

    cd data && sha256sum -c SHA256SUMS
