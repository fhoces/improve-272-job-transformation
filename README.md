# Improvement of "Job Transformation, Specialization, and the Labor Market Effects of AI" (Freund and Mann)

Authors' version of March 18, 2026.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds the code of one improvement made by the census of quantitative analyses of AI and the US economy.
It was carried out on 9 and 10 December 2026. It holds code, notes, tests and small outputs, and no input data.

## What is original and what is improved

| Folder | What it holds | Who wrote it |
|---|---|---|
| `original/` | A README: the authors published no code or data, and where we looked | (nothing of the authors' to copy) |
| `improved/` | Python code for every block behind Figure 10a (the model, its estimation, the automation scenario, the exposure scores, the worker panel, the occupational labor shares), the figure readers, tests, and every unstated choice listed with its page | the census project |

## How to get the data

The public inputs, with addresses and hashes, are listed in `improved/inputs/SOURCES.txt`. Two inputs are not public: the
NLSY79 extract is free from the Bureau of Labor Statistics (https://www.nlsinfo.org/investigator) after registration, and
the task clusters, task weights and time diaries come from paid language-model calls the authors describe but did not
publish. Neither was obtained here.

## Running

Python 3 with numpy, scipy, pandas, openpyxl, PyMuPDF and matplotlib. From `improved/`:

    python3 -I tests/test_model.py
    python3 -I tests/test_shock.py
    python3 -I tests/test_prep_nlsy.py
    python3 -I tests/test_exposure.py inputs/automation_gpt4_human_labels.tsv
    python3 -I code/labor_shares.py inputs out

Each test prints ALL PASS. `tests/montecarlo.py` (about 4 minutes) estimates the model on a made-up panel.
