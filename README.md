# When Can Delayed Labels Certify Lower Loss in Selective Prediction?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25541702.svg)](https://doi.org/10.5281/zenodo.25541702)

This repository accompanies the manuscript by Gezhi Zhao, Yi-Fei Tan, Hezerul Bin Abdul Karim and Ching King Chia. It studies whether two rules that use the same predictor have different total losses when only some outcomes are known. A strictly negative worst-case difference proves a saving.

## Start with the archived results

Use a fresh directory and CPython 3.12. The reference environment used Python 3.12.14. Install the pinned libraries from the root directory.

~~~sh
python -m venv .venv
# Activate .venv with the command for your shell.
python -m pip install -r requirements.txt
python -B run.py check
~~~

The default check needs no network access or model fitting after installation. Leave Python assertions enabled. The launcher verifies the manifest before comparing the archived results with the tables, plotted values, analytic examples, quota counts and joint bounds. It checks the outputs of the interval calculations. A fresh interval calculation requires the fitted arrays.

| Command after installation | What it does |
| --- | --- |
| `python -B run.py figures` | Verify the archive and draw all six figures from their separate inputs. Outputs go to `source/figures` and `qa`. Fonts can change with the system. |
| `python -B run.py inputs` | Read six archives already in `audit/raw`, verify their digests and compare both data loaders with the split counts. No training. |
| `python -B run.py full --jobs 4` | Acquire missing archives, train both sets of models, replay the histories, rebuild bounds and witnesses, and compare them with the archive. |
| `python -B run.py cached --jobs 4` | Repeat the calculations from a previous full run in this directory. Requires all six original archives and both sets of local model arrays. No training. |

Run a rebuild in a working copy. It replaces generated outputs there. The worker count applies to interval verification. The launcher limits numerical libraries to one thread per worker. Use the same Python, library and numerical environment for a close comparison. Model training and floating point optimization can vary across operating systems and BLAS libraries. A mismatch stops the comparison. Keep the original evidence and investigate the first difference before interpreting new results.

## Where to look

- [Data and methods](DATA.md) lists the inputs, splits, schedules, training windows and a worked trace. [Source URLs and archive digests](audit/inputs.json) identify the precise downloads.
- `audit/code/fit.py` fits the point predictors and the reliability model. `replay.py` evaluates the decisions. `verify.py` checks the budget algorithms against small exact instances.
- `refit/code/fitplus.py` saves training features and fitted coefficients, checks 112 common arrays per task and adds the 600-epoch sensitivity analysis. The remaining scripts produce paired comparisons and score bounds.
- `regions/code` separates the data available at each update from the subsequent audit, constructs the regions and checks the calculations independently.
- `analysis/evidence.py` reconstructs per-task counts, budget results, the prefix diagnostic and the local Elec2 trace. `regions_check.py` and `joint.py` propose bounds and witnesses. `rigorous.py` checks them with 128-bit ball arithmetic. `verify.py` checks the totals and produces `analysis/joint_28.csv`. `compare.py` compares regenerated results with the archive, allowing alternative witnesses that establish the same signs.
- `evidence/frozen` contains derived results. `reference` contains the additional checks and comparison tables. `source/tables` contains the numerical rows used in the article. The plot scripts and numerical figure inputs are in `source/figures`.

## Reading the results

At the cost threshold and 50% random return, the audit certified 135 of 329 realized savings. For 25% to 50%, disclosure reduced the original bound in 267 comparisons. Refitting raised it above the starting value in 75 of those comparisons. Two of the 75 lost a starting certificate. The counts describe repeated replays of the same archives.

In the primary tolerance check 584 cases held a certificate after disclosure. Among them 503 fitted rules kept it. At the Newton point the shifted ball, the scalar curvature bound and the full matrix certified 415, 424 and 475. Joint constraints certified four more. In 24 cases a parameter in the outer region gave a nonnegative bound. Such a parameter need not meet the gradient tolerance. Changing the center to the stored fit certified all 503 retentions. The tolerance comparison and the supplemental joint analysis have different scopes. See Appendix D for the arithmetic used in each.

## Software citation

Zhao, G., Tan, Y.-F., Abdul Karim, H. B., & Chia, C. K. (2026). *Reproduction code for "When Can Delayed Labels Certify Lower Loss in Selective Prediction?"* (v1.0.0) [Software]. Zenodo. [https://doi.org/10.5281/zenodo.25541702](https://doi.org/10.5281/zenodo.25541702)

Copyright (c) 2026 Gezhi Zhao. The software is distributed under the [MIT License](LICENSE).

## Distribution

The source archives, individual input rows, fitted arrays and generated row trace are excluded. Obtain the data under the terms set by their providers. The repository manifest covers the supplied files apart from the manifest itself. It excludes locally generated results. Keep local archives, caches and traces out of any shared copy. Use [CITATION.cff](CITATION.cff) for authorship. Funding was provided by MMU-TM R&D, Malaysia, under project RDTC/241132.
