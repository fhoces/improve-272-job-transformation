# Recorded choices (improvement of "Job Transformation, Specialization, and the Labor Market Effects of AI", March 18, 2026 version)

Each choice the paper does not settle, with its default and the paper line or page it rests on.
"Adviser" is the coordinating agent of the improvement.

## Figure readers (targets only)
- Figure 10 (PDF page 29) is read from its vectors. The fitted line of panel (a) and each line of panel (b) has 100 points (the plan said 101).
- Panel (a) has 46 filled dots against 61 occupations in the estimation (line 793 of the text). All 46 lie inside the axes; none are exact duplicates. A quadratic refit on the 46 dots, weighted by dot area, gives back the printed line (coefficients equal to three decimals), so the line was fitted on these 46 occupations. The other 15 are not explained by the page. Recorded, not a stop (adviser).
- Figure 9 (PDF page 28) is a raster. Scores are read to about 0.002. The names are typed from the rendered page; three are cut short by the authors.

## Labor shares (Appendix B.4, PDF pages 69 and 71)
- Numerator of B.6: sum_j s_oj * Comp_j, with Comp_j the college plus non-college labor compensation of the BEA-BLS account ("the same apportionment method as in (B.5)", footnote B.5). Confirmed by the adviser.
- Minor groups: SOC-2000 XX-X000 from the detailed codes. OES lines ending in 0 (525) stand in for detailed codes and are counted with them; none shares an industry with detailed codes under it. Result: 92 minor groups, against 96 in the paper's task weight matrix (OES has no military groups; the rest of the gap is not explained).
- Major groups: the OES XX-0000 lines. The printed checks name major groups, so the check runs on the major-group variant (adviser).
- Suppressed cells: default drop (the paper states no fill); variant fill, in which each parent line's wage bill, minus the bill of the reported lines under it, is split equally across the suppressed lines. The plan's "filled from the broad code" was not possible as written: broad lines rarely exist for the suppressed detailed codes.
- Annual wage "***" (28 lines, all airline pilots and flight attendants): h_mean * 2080 where h_mean is a number. On all 28 lines h_mean is "*", so they are dropped (default) or filled (variant).
- Years: default 1987 to 2020 on the 1987-2020 release (the paper's words). Variants: 1987 to 2018 on the same release (the overlap with the NLSY sample); 1987 to 2016 on the older vintage, as a vintage check (1998 from the later file).
- Sector 11: default keep (it maps by code at 2 digits, though OES 2002 covers only logging and agricultural support). Variant: drop.
- Government is dropped: OES sector 99 against BEA-BLS Federal and State and local, which carry no NAICS code.
- Averages: the arithmetic mean of the yearly nominal values.
- Two BEA-BLS rows carry longer names than their line in the "NAICS codes" sheet. They are matched by an explicit alias table, both to sector 51.
- The variant list was fixed before the run: {major, minor} x {drop, fill} x {1987-2020, 1987-2018, 1987-2016} x {sector 11 kept, dropped}, 24 variants. All are reported and none is chosen on the result.

### Labor-share results (public data; run, not matched)
Default variant (major groups, suppressed lines dropped, 1987 to 2020, sector 11 kept), against the paper (PDF page 71):
- Unweighted mean: 0.622 (paper 0.61).
- Minimum: 0.420, Installation, Maintenance, and Repair Occupations (paper: 0.49, Farming, Fishing, and Forestry Occupations).
- Maximum: 0.848, Community and Social Services Occupations (paper: 0.75, Legal Occupations).
- Farming 0.684, Legal 0.714.

Over the 12 major-group variants:
- The mean runs from 0.615 to 0.628.
- The minimum is always Installation, Maintenance, and Repair (0.419 to 0.423).
- The maximum is Community and Social Services (0.846 to 0.848) on the 1987-2020 release, and Education, Training, and Library (0.886 to 0.889) on the 1987-2016 vintage.
- Legal runs from 0.710 to 0.724.
- No variant gives the three printed numbers (stop 2). The adviser's answer: report as is, add no variant.

Dropping sector 11 moves Farming toward the printed 0.49: from 0.654-0.684 to 0.553-0.563. It also lowers the mean by 0.004 to 0.007. Neither setting is chosen.

Three guesses at where the paper's rule differs. These are guesses, not checked:
- (1) a different weight in B.4;
- (2) shares computed for the 61 or 96 NLSY occupations through a crosswalk rather than for OES groups;
- (3) VA_j net of some component.

## Model and estimator (code/model.py)
- Intercept: default "derived", (1 - LS_o)/LS_o * log(1 - LS_o) for the composite machine task, from the derivation in Appendix A.1 (PDF pages 44 to 45). The second line of the B.1 intercept (PDF page 51) prints log(LS_o) in that place; switch intercept="printed". The two differ by a constant per occupation that is the same in both regimes. A test shows it folds into the price levels: the likelihood is the same after log P_o is shifted by LS_o times the difference.
- delta_t (year means of eps) is held at 0. The estimated parameters on PDF page 53 are (nu, varsigma, sbar, Sigma_s, P), with no delta.
- Price normalization: log P of the first occupation is fixed at 0. A test shows that a common shift of sbar by c, with log P_o moved by -c * LS_o, leaves the likelihood (and B.2) unchanged.
- omega_o is implied by the first regime (omega_o = Y_o P_o^sigma / Y). Zero profits (10) then hold in both regimes once B.2 holds (tested).
- Conditional skill draws use Matheron's rule, not mu_cond + L_cond u as printed (PDF page 53). This is a departure in the mapping from fixed noise to draws, not in their distribution: a test reproduces the conditional mean and covariance of s given w. It avoids differentiating a Cholesky factor.
- eps is one shock per worker and year, common to all occupations (equation (5); B.1 step (iii)), so it cancels in (8). Y_o leaves out the common factor exp(eps), which cancels in B.2.
- Y_o is the mean over 5,000 fixed population draws (switch n_pop).
- Gradients are written by hand in numpy (no JAX or PyTorch installed; adviser agreed). They are checked against central finite differences with P' held fixed and with P' re-solved (the implicit-function term).
- Optimizer: plain stochastic gradient ascent on the batch mean log likelihood (PDF page 54); "adam" is a switch. The step, batches, epochs and starting values are not printed by the paper.

## Automation scenario (code/shock.py)
- Delta mu: default "direct", that is mu' - mu from the intercept of Appendix A.1 (PDF pages 44 to 45). Switch --dmu printed.
  - The printed form of equation (11) (PDF pages 13 to 14) and the direct form agree only when the pre-shock log price is 0. Otherwise they differ by alpha* log P / (LS LS').
  - The text does not say which is meant; it may be a typo or a normalization it does not state.
  - Evidence, a code check on made-up numbers, not a result (full automation of one task, LS = 0.7):

| log P | log P' | direct | printed (11) | gap |
|---|---|---|---|---|
| 0 | 0 | -0.05698 | -0.05698 | 0 |
| 0 | 0.1 | +0.09235 | +0.09235 | 0 |
| 0.3 | 0.3 | -0.03758 | -0.01818 | +0.0194 |
| -0.5 | -0.2 | +0.35866 | +0.32633 | -0.0323 |

  - With the GE term read as (log P' - log P)/LS', the printed form equals the direct one in every row. The adviser accepted the direct default.
- Partial automation follows A.3 (PDF page 47), including the constant Gamma. The automated fraction is zeta_tau = constant x cluster score, with constant 1 as the default (switch --zeta-constant; line 1352 says "proportional"; T3). A test checks the wage after partial automation against a numerical solution of the firm problem.
- Thresholds (A.6, PDF page 48): z_tau - log r is set so that the mean of exp(w), over workers in the occupations they chose, is unchanged, with prices and choices held fixed. Tasks are taken from the most exposed down, each from the equilibrium after the previous step (PDF page 49; footnote 26). A task that no worker's occupation uses gets threshold 0 (noted in steps.csv).
- New prices: omega and sigma are fixed, so log P - log P0 + (1/sigma)(dlog Y_o - dlog Y) = 0 against the pre-shock state. They are solved by Newton.
- Held fixed across the shock: each worker's skills s and preference shocks (Gumbel, scale nu). varsigma = 0 (footnote 24), so eps = 0. 50,000 workers (line 1037).
- The pre-shock economy is the post-2000 regime (A2) at the prices P' solved from B.2. Occupational output in market clearing uses choice probabilities (equation (3)); wage changes use the realized choices.
- A stayer chooses the same occupation in t-1 and t.
- Figure 10b decomposition for stayers: "No Job Transformation" = Delta mu of the occupation; "Job Transformation" = (A' - A) s.
  - This is an additive decomposition, not a re-solved economy.
  - Support: the three lines read from the vectors of Figure 10b satisfy Total = No Job Transformation + Job Transformation within 1e-5 at every point.
- Effective exposure = sum_tau zeta_tau A_o,tau with the pre-shock A. The fit is the quadratic of the occupation averages, weighted by pre-shock employment shares (np.polyfit with weights equal to the square root of the share).

## Exposure scores (code/exposure.py)
- Column: gpt4_automation (switch). human_automation is filled on 100 lines only.
- Labels counted as "fully or almost fully automatable": T3 and T4 (switch; the plan's open point T2). The paper names no label.
- The public label file has 19,265 task lines; the paper uses 18,796 micro-tasks (line 799). The difference is not explained here.

## NLSY79 preparation (code/prep_nlsy.py), not run on data
Switches and defaults:
- samples kept: 1 to 8 (codes as far as I know, not checked);
- hours: strictly above 35;
- primary job: the most weekly hours;
- ties: lowest job number;
- top code: keep, none applied;
- years with no interview: skip;
- minimum employment share: 0.003.
The occupation crosswalk (Sanders 2012) and the CPI series are inputs, not on the disk.

## Monte Carlo code test (tests/montecarlo.py), made-up data, not a result
- Made-up economy: 4 tasks, 6 occupations, two A regimes, 8,000 workers x 6 years (3 before, 3 after). n0 = 40, 3,000 population draws, seed 0.
- Plain SGD (the paper's update): step 0.02, 4 batches, 300 epochs. Start: nu 0.5, varsigma 0.5, sbar 0, L = 0.5 I, log P 0. The paper prints none of these settings.
- Standard errors come from the numerical Hessian of the mean log likelihood at the estimate (central differences of the analytic gradient); simulation error is ignored.
- sbar is weakly identified in a small economy. In the pre-2000 regime alone, any shift d of sbar is offset by log P_o moved by -LS_o A_o d; only the change in A and the B.2 restriction pin it down.
