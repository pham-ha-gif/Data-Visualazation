# Bank Marketing: Research Through Data Visualization

This repository studies subscription to a Portuguese bank's term deposit using the UCI Bank Marketing dataset. It combines exploratory charts and logistic regression to answer three questions:

- **RQ1:** How do subscription rates differ across customer groups and contact channels?
- **RQ2:** How do subscription rates vary by contact month and previous campaign outcome?
- **RQ3:** Which associations remain after adjusting for several customer, contact, and campaign features at once?

This repository contains the reproducible analysis deliverable: source data, notebooks, code, generated figures, dependencies, and instructions. The figures report associations in observational data; they do not show that a feature causes a subscription.

## Answers to the reviewer's three questions

| Reviewer question | Answer |
|---|---|
| Which data were used? | `data/bank-additional-full.csv`, the full UCI Bank Marketing additional dataset. It contains 41,188 calls recorded from May 2008 to November 2010. Source, license, and attribution are in [`data/README.md`](data/README.md). |
| Which steps generated the figures? | Notebook 02 generates Figures 01-06; Notebook 03 generates Figures 07-11. The figure index below maps each file to its plotting function. Notebook 01 creates the processed data and VIF audit tables used by later steps. |
| Which assumptions and checks matter? | `duration` is excluded to prevent post-call leakage; `pdays=999` is treated as a no-prior-contact sentinel; VIF screening checks predictor overlap; numeric scaling uses training-set statistics; HC1 robust standard errors are used for model intervals; a sensitivity fit adds `previously_contacted`. See the notebook explanations and [`docs/DECISIONS.md`](docs/DECISIONS.md). |

## Findings

| Research question | Finding | Evidence and limits |
|---|---|---|
| **RQ1 — How do subscription rates differ across customer groups and contact channels?** | Rates were 14.7% for cellular calls and 5.2% for telephone calls. They were highest for students (31.4%) and retired customers (25.2%), and lowest for blue-collar customers (6.9%). | Figure 02 compares rates for channel, job, and education; Figure 04 compares group shares of calls and subscriptions. These are descriptive differences, not causal effects. Figure 06 is only a CPA scenario based on equal assumed call costs. |
| **RQ2 — How do rates vary by contact month and previous campaign outcome?** | Rates ranged from 6.4% in May to roughly 44–51% in March, September, October, and December. The raw rate after a previous campaign success was 65.11% (n=1,373; 95% Wilson CI 62.55%–67.59%), versus 14.2% after failure and 8.8% when no prior outcome was recorded. | Figures 03 and 05 show month and prior-outcome patterns, including their combination with contact channel. The dataset spans multiple years but the month chart does not resolve year-specific trends, so stable seasonality cannot be inferred. |
| **RQ3 — Which associations remain after adjustment?** | In the primary logistic fit, prior campaign success had adjusted OR 4.65 (95% CI 3.75–5.76) versus prior failure. With `previously_contacted` added in the sensitivity fit, this fell to OR 1.75 (95% CI 1.11–2.75). The adjusted telephone-versus-cellular OR was 0.621, compared with crude OR 0.319. Test ROC-AUC was 0.797. | Figures 07–10 show predictor overlap and odds-ratio comparisons; Figure 11 checks test-set ranking. The sensitivity change shows dependence on contact-history specification. Calibration was not assessed, and observational associations do not establish causation. |

### Figure → RQ → conclusion

| Figure | RQ | Conclusion supported |
|---|---|---|
| 01 — Outcome distribution | RQ1, RQ2 (baseline) | Subscriptions are a minority outcome (overall rate 11.27%), providing context for subgroup rates. |
| 02 — Group rates | RQ1 | Rates differ by channel, job, and education; cellular, student, and retired groups have higher observed rates. |
| 03 — Month and prior outcome | RQ2 | Rates vary across months and are much higher after previous campaign success. |
| 04 — Call/subscription shares | RQ1, RQ2 | Some groups contribute a different share of subscriptions than their share of calls. |
| 05 — Channel × prior outcome heatmap | RQ2 | Prior-outcome patterns vary across contact channels; small cells should be read with their uncertainty. |
| 06 — CPA scenario | RQ1 (scenario) | Under equal assumed call costs, higher response rates imply lower illustrative CPA; this is not observed spending. |
| 07 — Macro correlation | RQ3 (model check) | Macro predictors overlap, motivating screening before the adjusted model. |
| 08 — Adjusted ORs | RQ3 | Several associations remain conditional on the other included features. |
| 09 — Crude vs adjusted OR | RQ3 | Adjustment changes the telephone/cellular contrast, showing the crude comparison does not capture the same association. |
| 10 — Sigmoid and 2×2 example | RQ3 (interpretation) | Illustrates how logistic regression maps predictors to probabilities and how a crude OR is calculated. |
| 11 — ROC, gain, and lift | RQ3 (ranking check) | The fitted model separates and ranks outcomes on the test set (ROC-AUC 0.797); this does not assess calibration or causality. |

## Quick start

Verified with Python 3.15.2. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the notebooks in order with Jupyter, opening each notebook from the repository root:

1. `notebooks/01_data_processing.ipynb` creates `data/processed/train.csv`, `test.csv`, `metadata.json`, and the three VIF tables.
2. `notebooks/02_eda.ipynb` creates Figures 01-06 in `figures/`.
3. `notebooks/03_logistic_model.ipynb` creates Figures 07-11 in `figures/` and evaluates the model on the held-out test set.

The full run took about one minute in the verified environment; the model fit is the slowest step. Runtime varies by computer. To check formatting and lint:

```powershell
python -m black --line-length 100 src
python -m ruff check src
```

`data/processed/` is generated by Notebook 01 and is intentionally not required in the repository. Run Notebook 01 before Notebook 03.

## Figure index

| Figure | Notebook | Plotting function | Purpose |
|---|---|---|---|
| `01_outcome_base.png` | 02 EDA | `plotting.outcome_base` | Show the overall outcome distribution. |
| `02_rq1_group_rates.png` | 02 EDA | `plotting.group_rates` | Compare subscription rates across contact channel, job, and education. |
| `03_rq2_month_prior_outcome.png` | 02 EDA | `plotting.month_prior_outcome` | Compare call volume and rates by month and previous campaign outcome. |
| `04_dumbbell_contribution.png` | 02 EDA | `plotting.contribution` | Compare each group's share of calls with its share of subscriptions. |
| `05_heatmap_contact_poutcome.png` | 02 EDA | `plotting.contact_heatmap` | Compare rates across channel and previous outcome. |
| `06_cpa_scenario.png` | 02 EDA | `plotting.cpa_scenario` | Show an illustrative cost-per-subscription scenario. |
| `07_macro_correlation.png` | 03 Logistic model | `plotting.macro_correlation` | Show overlap among macroeconomic predictors. |
| `08_forest_or.png` | 03 Logistic model | `plotting.forest_plot` | Compare adjusted odds ratios and confidence intervals. |
| `09_crude_vs_adjusted_or.png` | 03 Logistic model | `plotting.crude_adjusted` | Compare raw and adjusted odds ratios. |
| `10_logistic_sigmoid_2x2.png` | 03 Logistic model | `plotting.sigmoid_example` | Explain the sigmoid curve and a worked 2-by-2 comparison. |
| `11_roc_gain_lift.png` | 03 Logistic model | `plotting.ranking_evaluation` | Check ranking performance on the test set. |

## Method in plain English

1. **What problem does logistic regression solve?** It estimates the probability of a yes/no outcome from recorded features. Here the outcome is whether a call resulted in a subscription.
2. **Why does it fit RQ3?** RQ3 asks which relationships remain when several features are considered together. Logistic regression estimates an association for each feature while holding the other included features fixed.
3. **What data does it need?** It needs a binary outcome and predictor values. This analysis uses only features available before a call; `duration` is known only after the call and is excluded.
4. **How does it work?** It adds weighted features into a score and maps the score to a probability with the sigmoid function:

   ```text
   z = beta_0 + beta_1*x_1 + ... + beta_p*x_p
   P(subscribed = 1 | x) = 1 / (1 + exp(-z))
   ```

   `x_j` is a feature, `beta_j` its estimated weight, and `z` the linear score.
5. **What do the outputs mean?** `exp(beta_j)` is an odds ratio (OR). OR above 1 means higher odds relative to the stated reference group; OR below 1 means lower odds. A confidence interval describes uncertainty around the estimate. ROC-AUC, gain, and lift describe ranking on held-out data, not cause and effect.

## Glossary

See [`docs/GLOSSARY.md`](docs/GLOSSARY.md) for plain-language definitions and examples of the statistical terms used in the project.

## Assumptions and limitations

- `duration` is dropped because it is only available after a call.
- `pdays=999` means no prior contact. The pipeline creates `previously_contacted` and sets the sentinel-coded `pdays` value to zero.
- `unknown` is retained as a recorded category.
- The VIF cutoff is a screening rule, not proof that the model is free from all collinearity.
- Scaling parameters are calculated on training data and reused on test data.
- HC1 changes the estimated uncertainty to be more robust to unequal variance; it does not fix confounding, bias, or dependence between repeated customers.
- Rows have no customer ID and the random split is not time-based. Results may not represent future campaign performance.
- Calibration is not evaluated. No causal claim is made.
- The CPA figure assumes equal cost per call across channels; it is an illustrative scenario, not observed spend.

## Key references

- S. Moro, R. Laureano, and P. Cortez, “Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology,” ESM 2011. [Original study](https://hdl.handle.net/1822/14838).
- S. Moro, P. Rita, and P. Cortez, “Bank Marketing” [Dataset], UCI Machine Learning Repository, 2014. [Dataset page and license](https://archive.ics.uci.edu/dataset/222/bank+marketing), DOI: [10.24432/C5K306](https://doi.org/10.24432/C5K306).
- H. White, “A Heteroskedasticity-Consistent Covariance Matrix Estimator and a Direct Test for Heteroskedasticity,” *Econometrica*, vol. 48, no. 4, 1980.
- E. B. Wilson, “Probable Inference, the Law of Succession, and Statistical Inference,” *Journal of the American Statistical Association*, vol. 22, no. 158, 1927.

## AI assistance and my own contribution

AI tools assisted with code cleanup, documentation, and reproducibility checks. The student remains responsible for understanding and verifying the analysis and for describing their own decisions.

> **TODO(student):** In your own words, list which research questions, data choices, analytical decisions, and conclusions you made or independently checked. Explain any AI-generated suggestions you changed or rejected.
