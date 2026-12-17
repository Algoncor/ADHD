# Integrating reaction time dynamics and error distribution in visual stimulus tasks

Analysis code for the manuscript *Integrating reaction time dynamics and error distribution in visual stimulus tasks* (under review).

Authors: Pedro Fernández de Córdoba, Álvaro González Cortés, David López Carbonell and Esperanza Navarro-Pardo.

## Overview

The code implements a framework to analyse response times and errors in continuous performance tasks with functionally equivalent stimuli. It proceeds in three stages.

1. **Error analysis.** The number of errors of each participant is examined for serial independence (Wald–Wolfowitz runs test) and for stability across the session (Cochran's Q test). A logit-normal-Binomial model is then fitted to the error counts, and each participant is tested against the model fitted to the remaining participants.
2. **Latency analysis.** A truncated ex-Gaussian distribution is fitted to the correct-response latencies of each participant. Its parameters are represented by the mean RT M, its standard deviation D and the shape parameter ω = σ/D, and the covariance matrix of their estimation error is obtained from a parametric bootstrap. The latencies of commission errors are compared with those of correct responses through the probability integral transform.
3. **Joint model.** A hierarchical model of (log M, log D, ω, logit p) separates the differences between participants from the estimation error of the latency parameters and from the binomial variability of the error counts. The analysis includes normality tests, an atypicality index based on a Mahalanobis-type distance and a principal component analysis.

## Repository contents

| File | Description |
|---|---|
| `error_block.py` | Error analysis (Sections 2.2 and 3.1 of the paper). |
| `latency_block.py` | Latency analysis (Sections 2.3 and 3.2). |
| `joint_block.py` | Joint model, normality tests, atypicality index, principal components and nonparametric bootstrap (Sections 2.4 and 3.3). |
| `synthetic_data.csv` | Synthetic dataset with the same format as the original data. |

## Data format

One row per trial, ordered by trial within each participant, with two columns.

| Column | Description |
|---|---|
| `id` | Participant identifier. |
| `rt` | Signed response time in ms. `rt > 0` is a correct response, `rt < 0` a commission error with latency `|rt|`, and `rt = -2500` an omission (no response within the 2500 ms window). |

Each participant has 166 trials.

## Synthetic data

The original data are available from the corresponding author on reasonable request. `synthetic_data.csv` is provided only to verify that the code runs. Its 136 synthetic participants are drawn from the population distribution estimated with the joint model in the paper. About three quarters of their errors are commission errors, faster than correct responses, and the rest are omissions. Error rates are slightly higher in the first trials. **The synthetic data do not reproduce the results reported in the paper.**

## Requirements

Python 3.11 with the following packages (versions used in the paper):

- numpy 2.3.5
- pandas 2.3.3
- scipy 1.15.3
- statsmodels 0.14.5
- scikit-learn 1.5.0
- pingouin 0.5.5
- joblib 1.5.2
- matplotlib

## Usage

1. Set the data path at the top of `error_block.py` and `latency_block.py` (variable `path`), and the working folder in `joint_block.py` (`os.chdir`).
2. Run the scripts in this order:

```
python error_block.py
python latency_block.py
python joint_block.py
```

`joint_block.py` reads `representation.csv`, which is written by `latency_block.py`.

`latency_block.py` runs a parametric bootstrap with 5000 replicates per participant and may take a long time. It runs in parallel on all available cores (`N_JOBS = -1`).

## Outputs

| Script | Files |
|---|---|
| `error_block.py` | `error_results.csv`; `Figure1.pdf` to `Figure4.pdf` |
| `latency_block.py` | `latency_fit.csv`, `representation.csv`, `bootstrap_refits.npz`; `Figure_PIT.pdf` |
| `joint_block.py` | `joint_mean.csv`, `joint_sigma.csv`, `joint_pca.csv`, `atypicality.csv`, `joint_bootstrap.csv` |
