# Replication package — "From Swiss Cheese to Signal"

Reproduces every number in Sections 5.1–5.5 of the manuscript.

## Data
VERIS Community Database (VCDB), commit f6f98c00f66ab35f5b49977a5852ce94a5bb31d1 (30 Sep 2026), CC BY-SA 4.0.

    git clone https://github.com/vz-risk/VCDB.git /root/VCDB
    cd /root/VCDB && git checkout f6f98c00f66ab35f5b49977a5852ce94a5bb31d1

## Environment
Python 3.13, pandas, numpy, scipy, scikit-learn 1.9, statsmodels.

## Run order
1. `python build.py`    — flattens 10,047 validated JSON records into vcdb.pkl
2. `python analysis.py` — RQ1 crosswalk and coverage, RQ2 channel tests, RQ3 escalation logit and industry-year panel,
                          validity (kappa) and near-miss definition sensitivity -> results.json, results2.json
3. `python nlp.py`      — RQ4 narrative triage, de-identification at receipt, temporal hold-out, length quintiles,
                          Veterans Affairs exclusion -> nlp_results.csv, nlp_extra.json

Seeds: StratifiedKFold(random_state=42); bootstrap rng seed 0 (300 replicates).

## Output files included
- results.json      tiers, coverage, channel x tier, logit odds ratios, escalation rates, panel model, era shares
- results2.json     kappa vs analyst impact rating; tiers under definitions D1/D2/D3; channel shares under D2
- nlp_results.csv   macro-F1 (bootstrap CI), AUC, AP per task x model x text version
- nlp_extra.json    temporal hold-out, length quintiles, top features, Veterans Affairs exclusion
