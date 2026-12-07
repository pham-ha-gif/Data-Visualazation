# Project decision log

| Decision | Alternatives | Reason | Evidence / location |
|---|---|---|---|
| Drop `duration` from pre-call predictors | Include it as a feature | **TODO(student):** Explain in your own words why call duration is unavailable at the prediction time studied. | `src/modeling.py`; Notebook 01 |
| Treat `pdays=999` as a no-prior-contact sentinel; create `previously_contacted` | Treat 999 as 999 days; use only the binary flag | **TODO(student):** Explain the encoding choice and what information each variable retains. | `src/modeling.py`; `metadata.json` |
| Merge `illiterate` into `other` education | Keep it as a separate category | **TODO(student):** Explain whether the rare category needs merging and what stability means here. | `src/modeling.py` |
| Remove macro predictors iteratively when VIF exceeds 10 | Keep all macro predictors; use another cutoff | **TODO(student):** Justify the cutoff and explain its limitations. | `src/config.py`; `data/processed/vif_macro.csv` |
| Use a stratified random 80/20 split with seed 42 | Time split; another proportion or seed | **TODO(student):** Explain why this split fits the question and discuss the chronological structure of the data. | `src/config.py`; Notebook 01 |
| Standardise numeric predictors using training-set mean and sample standard deviation | No scaling; scale using all rows | **TODO(student):** Explain the purpose of scaling and why test rows do not determine the scale. | `src/modeling.py`; `metadata.json` |
| Use HC1 robust covariance estimates | Default covariance; another robust estimator | **TODO(student):** Explain what HC1 adjusts and what it does not address. | `src/modeling.py`; Notebook 03 |
| Fit a sensitivity model that retains `previously_contacted` | Report only the primary model | **TODO(student):** Explain what change in the `poutcome_success` estimate tells you. | Notebook 03 |
| Use unit call costs in the CPA scenario | Use channel-specific measured costs | **TODO(student):** State why this is only an illustration and what cost data would improve it. | `src/config.py`; Notebook 02 |
