# Improvement report: Job Transformation, Specialization, and the Labor Market Effects of AI

| | |
|---|---|
| Study | Job Transformation, Specialization, and the Labor Market Effects of AI |
| Authors | Caroline Freund and Lukas Mann |
| Version used | Authors' version of March 18, 2026 |
| Census score before | 3 of 7: method described in detail; no code or data published |
| Census score after | 4 of 7: code exists for every block, but two inputs (the task data from paid model calls and the NLSY79 panel) were not obtained, so it does not run to the paper's result; mark "our code" |
| Date | 9 and 10 December 2026 |
| Done by | Claude Opus 5.5, as the agent that wrote the code and as a second agent that advised it and checked the work, under the census project's improvement protocol |
| Cost | 13.11 dollars at list prices (writing the code and its tests 11.00; search for materials, advice and checks 2.11). Writing the improvement plan cost 4.51 more |

## 1. Summary
The authors published no code. This repository adds Python code, written from the paper, for every block behind its main
output, Figure 10a: the average wage change by occupation against its exposure to AI automation. The model, its
estimation and the automation scenario are tested on made-up data. One block runs on public data, the occupational
labor shares, and it does not match the paper's printed numbers. The score rises from 3 to 4 of 7.

## 2. What the authors published
The paper, with no code or data. Details in `original/README.md`.

## 3. What was improved
- **The model and its estimation** (`improved/code/model.py`): the wage equation, occupation choice, demand and zero
  profits, the price restriction across task regimes solved by Newton's method, the simulated likelihood, and its
  gradient with the implicit-function term, written by hand.
- **The automation scenario** (`shock.py`): partial automation, the thresholds task by task, new prices, wage changes
  for simulated workers, and the split of Figure 10b into the effects with and without job transformation.
- **Exposure scores** (`exposure.py`), **the worker panel** (`prep_nlsy.py`, with the list of variables an extract
  needs) and **the occupational labor shares** (`labor_shares.py`, Appendix B.4).
- **Readers of the paper's figures** (`read_fig10.py`, `read_fig9.py`), which give the targets.
- **Every unstated choice as a switch**, with its page (`improved/CHOICES.md`).

## 4. How it was checked
- Tests on made-up data, run by the agent that wrote the code and again by the second agent from a fresh copy of this
  repository: 12 checks on the model (the analytic gradient against finite differences, the likelihood against a
  brute-force integral), 9 on the scenario, 3 on the exposure scores, 8 on the panel. All pass. A Monte Carlo estimation
  on a made-up panel recovers the 21 made-up parameters (correlation 0.98, every gap within 1.4 standard errors).
- The targets read from Figure 10a: the fitted line is +4.0 percent at exposure 0.10 and -34.8 percent at the most
  exposed, the paper's "around 4%" and "as much as 35%". A refit on the 46 dots of the figure gives the line back, so the
  line was fitted on 46 occupations, against 61 in the estimation; the page does not explain the other 15.
- The labor shares, on public data: an average of 0.62 against the paper's 0.61, but the lowest group is Installation,
  Maintenance, and Repair (0.42) and the highest Community and Social Services (0.85), against the paper's Farming (0.49)
  and Legal (0.75). Over 24 variants fixed before the run (groups, suppressed cells, years, the farm sector), none gives
  the paper's three numbers, and none was chosen on the result. Where the paper's rule differs is not known.
- Equation (11) on page 14, the change in the wage intercept, can be read two ways. The printed form and the change
  computed from the intercept of Appendix A.1 agree only when the log price before the shock is 0; otherwise they differ
  by a term in that price. It may be a typo or a normalization the text does not state. The code uses the appendix form
  and keeps the printed one as a switch. Shown on made-up numbers in `improved/CHOICES.md`; it is a code check, not a
  result.

## 5. What it does not do
- It does not run to Figure 10a. The task clusters, task weights and time diaries need paid language-model calls, and
  the worker panel needs an NLSY79 extract; neither was part of this work.

## 6. Choices the paper does not state
All in `improved/CHOICES.md`. The main ones: the form of equation (11), the normalization of prices, how the labor
shares treat suppressed cells and the farm sector, and how a worker who stays in an occupation is defined.

## 7. How to get the data
See the top README and `improved/inputs/SOURCES.txt`.

## 8. How to run it
Commands in the top README.

## 9. Files
- `original/`: a README on what the authors published and where we looked.
- `improved/`: the code, the figure targets (`targets/`), the labor-share outputs (`out/`), the tests and the Monte
  Carlo outputs (made-up data, labelled as such), the code's README and choices, and the input sources.
