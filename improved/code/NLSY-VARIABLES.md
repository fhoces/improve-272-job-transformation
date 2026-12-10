# Variables a later NLSY79 extract needs (for prep_nlsy.py)

The extract is not part of this improvement (the project lead's answer 38). A later tier would download it from NLS Investigator (NLSY79 cohort, survey years 1979 to 2018), as a wide CSV. Then map its columns to the concepts below in VARMAP.csv (columns concept, year, job, column).

Concepts, one per respondent:
- id: the respondent identifier (case ID).
- sample_id: the sample identification code. Codes 1 to 8 are the cross-sectional sample, 9 to 14 the supplemental oversamples, 15 to 20 the military sample, as far as I know (not checked against the codebook). prep_nlsy.py keeps 1 to 8 by default (switch --samples).

Concepts, for each survey year and each job reported that year (job 1 to the last job number in the extract):
- occ: the occupation code of the job.
- wage: the hourly rate of pay of the job, in cents.
- hours: the usual hours worked per week at the job.

Concept, for each survey year:
- scheme: the census occupation classification used for that year's codes. It is a fixed value per year (written "=name" in VARMAP.csv) or a column. The code scheme changes over the survey years. The crosswalk file must cover every scheme that appears.

Other inputs:
- CROSSWALK.csv: census occupation codes to SOC-2000 detailed codes, from the crosswalks of Sanders (2012), following Lise and Postel-Vinay (2020). Not on the disk.
- CPI.csv: the CPI-U annual averages with 1982-1984 = 100, for each survey year.

The question names and reference numbers of these variables are not listed here, because they were not checked against the NLSY79 codebook.
