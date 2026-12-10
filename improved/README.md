# Code for "Job Transformation, Specialization, and the Labor Market Effects of AI" (Freund and Mann, version of March 18, 2026)

The authors published no code and no data. This folder holds code written from the paper for every block of the analysis behind Figure 10a, the paper's main output: the average wage effects by occupational exposure.

- It runs one block on public data: the occupational labor shares. It reads two targets from the paper's figures.
- It tests the model, estimation and scenario code on made-up data, as the paper does in Section 3.3.
- The chain does not run to Figure 10a. The task clusters and task weight matrices need paid language-model calls, and the worker panel needs an NLSY79 extract. Neither is part of this work.

Page numbers are pages of the PDF (the printed page number is one less in the main text). Line numbers are lines of a text copy of the paper. Every choice the paper does not settle is listed, with its default, in `CHOICES.md`.

## Scripts (code/)

| Script | What it does | Runs on |
|---|---|---|
| `read_fig10.py PDF OUTDIR` | Reads Figure 10 (PDF page 29) from its vector drawing: dots, rings, the fitted line of panel (a), the three lines of panel (b). Calibrates each axis on its ticks and refits the weighted quadratic on the dots. | the paper's PDF |
| `read_fig9.py PDF OUTDIR` | Reads Figure 9 (PDF page 28, a raster): the 15 cluster exposure scores, by fitting a circle to each bubble. | the paper's PDF |
| `labor_shares.py INPUTS OUTDIR` | Occupational labor shares, Appendix B.4 (equations B.4 to B.6), from BLS OES 2002 and the BEA-BLS industry production accounts. Runs 24 variants fixed before the run. | public data |
| `model.py` | Wage equation, choice probabilities (8), occupational demand and zero profits (9), (10), the price restriction across A regimes (B.2), the simulated likelihood (B.1, B.3) with gradients written by hand, including the implicit-function term, and stochastic gradient ascent. | made-up data (tests) |
| `shock.py PARAMS.json EXPOSURE.csv OUTDIR` | The automation scenario: partial automation (A.3), thresholds (A.6) task by task, new prices, wage changes for 50,000 simulated workers, occupation averages, stayers and leavers, the decomposition of Figure 10b, the weighted quadratic fit. | made-up data (tests) |
| `exposure.py LABELS.tsv ASSIGNMENT.csv OUT.csv` | Cluster exposure scores: the share of a cluster's micro-tasks rated automatable in the public label file of Eloundou et al. (2023). | public labels with a made-up assignment (test) |
| `prep_nlsy.py EXTRACT VARMAP CROSSWALK CPI OUT` | The NLSY79 worker panel (lines 785 to 794). `NLSY-VARIABLES.md` lists what an extract needs. | made-up extract (test) |

All scripts take their input and output folders from arguments. Python 3 with numpy, scipy, pandas, openpyxl, PyMuPDF (fitz) and matplotlib. Run with `python3 -I`.

## Inputs (inputs/, hashes in inputs/SHA256.txt)

- `nat4d_2002_dl.csv`: BLS Occupational Employment Statistics, May 2002, national by 4-digit NAICS industry.
- `BEA-BLS-industry-level-production-account-1987-2020.xlsx`: BEA/BLS Integrated Industry-level Production Account, archive data 2022 (the release covering 1987 to 2020), from bea.gov.
- `BEA-BLS-industry-level-production-account-1987-1998.xlsx` and `...-1998-2016.xlsx`: the earlier release (June 2018), used as a vintage check.
- `automation_gpt4_human_labels.tsv`: task-level labels from the public package of Eloundou, Manning, Mishkin and Rock (2023).

## What runs and what it gives

- **Figure readers** (targets/). The fitted line of Figure 10a is +0.0398 at exposure 0.10, peaks at +0.0460 at 0.141, and ends at -0.348 at 0.4655. These are the paper's "4%" and "35%" (lines 58 to 59, 145 to 146).
  - A quadratic refit on the 46 dots, weighted by dot area, gives the printed line back. So the line was fitted on these 46 occupations, against 61 in the estimation.
  - The Figure 9 scores have a top cluster at 0.623.
- **Labor shares** (out/). They run on public data and do not match the paper's three numbers (mean 0.61, minimum 0.49 Farming, maximum 0.75 Legal).
  - The default variant gives a mean of 0.622, a minimum of 0.420 (Installation, Maintenance, and Repair) and a maximum of 0.848 (Community and Social Services).
  - All 24 variants are in `out/labor_shares_summary.csv`. None was chosen on the result.
- **Model, scenario, exposure and panel code** run only in tests on made-up data or a made-up assignment. No number from them is a result.

## Tests (tests/)

From this folder:

```
python3 -I tests/test_model.py
python3 -I tests/test_shock.py
python3 -I tests/test_exposure.py inputs/automation_gpt4_human_labels.tsv
python3 -I tests/test_prep_nlsy.py
python3 -I tests/montecarlo.py
```

Each of the first four prints a PASS line per check and ends with `ALL PASS`. `montecarlo.py` (about 6 minutes) writes `tests/montecarlo.csv`, `tests/montecarlo_settings.txt` and `tests/montecarlo_fig10a.png`, labelled as a code test on made-up data. Tests that write made-up files put them in a temporary folder under tests/ and delete it at the end.

The figure readers and the labor shares are rerun with:

```
python3 -I code/read_fig10.py PATH/TO/paper.pdf targets
python3 -I code/read_fig9.py PATH/TO/paper.pdf targets
python3 -I code/labor_shares.py inputs out
```

## Not built, and why

- The extraction of skills from the O*NET micro-tasks (GPT-4o), their embeddings and clustering into 38 clusters, and the cluster labels (o3-mini-high). These need paid model calls.
- The time diaries that give the task weight matrices A before and after 2000 (o3-mini-high). Paid model calls.
- The NLSY79 extract and the census-to-SOC-2000 crosswalk of Sanders (2012). The extract is excluded for now; the code is written and tested.
- Hence no estimation on data and no simulation to Figure 10a. Figure 1 prints only part of the post-2000 matrix (9 of 38 task names, 13 of 96 occupation names), so it cannot stand in for A.
