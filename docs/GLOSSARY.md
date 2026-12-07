# Statistical glossary

| Term | Plain-language definition and small example | Where it appears |
|---|---|---|
| Target | The outcome being explained or predicted. `subscribed` is 1 for yes and 0 for no. | Processing and model notebooks |
| Feature | A recorded input used to describe an observation, such as age or contact channel. | Processing and model notebooks |
| Train/test split | Separate rows used to fit a model from rows used to evaluate it. | `src/modeling.py`; Notebook 01 |
| Stratified split | A split that keeps the positive-outcome share similar in train and test. | `src/modeling.py`; Notebook 01 |
| Standardisation (z-score) | Subtract the training mean and divide by the training standard deviation. A z-score of 1 is one standard deviation above the mean. | `src/modeling.py`; Notebook 01 |
| Data leakage | Using information unavailable at prediction time. Call duration is known only after the call. | Notebook 01 |
| Sentinel value | A special code representing a state, not a measured amount. `pdays=999` means no earlier contact. | `src/modeling.py`; Notebook 01 |
| One-hot / dummy variable | A 0/1 column marking a category, such as `contact_telephone`. | `src/modeling.py`; Notebook 03 |
| Reference category | The category used as the comparison group. Other category odds ratios are relative to it. | `metadata.json`; Notebook 03 |
| Logistic regression | A model that converts a weighted sum of features to a probability from 0 to 1. | `src/modeling.py`; Notebook 03 |
| Log-odds | The logarithm of odds. Logistic regression models log-odds as a linear sum. | Notebook 03 |
| Odds | Probability of an event divided by probability it does not happen. A 1-in-4 chance has odds 1:3. | `src/stats_utils.py`; Notebook 03 |
| Odds ratio (OR) | A ratio comparing two groups' odds. OR=2 means the first group's odds are twice the reference group's odds. | `src/stats_utils.py`; Notebook 03 |
| Confidence interval (CI) | A range describing uncertainty around an estimate. | Notebooks 02 and 03 |
| Wilson interval | A confidence interval for a proportion that works well for small groups and rates near 0 or 1. | `src/stats_utils.py`; Notebook 02 |
| Robust standard error (HC1) | An uncertainty estimate adjusted for unequal residual variance. It does not remove confounding or dependence. | `src/modeling.py`; Notebook 03 |
| Multicollinearity | Strong overlap among input columns, which can make individual coefficients unstable. | Notebook 01 |
| Variance inflation factor (VIF) | A measure of how much one predictor is explained by other predictors. VIF=1 indicates no linear overlap. | `src/stats_utils.py`; Notebook 01 |
| ROC curve | Shows the trade-off between finding positive cases and incorrectly flagging negative cases across score cutoffs. | Notebook 03 |
| ROC-AUC | Area under the ROC curve. 0.5 is random ranking; 1 is perfect ranking. | Notebook 03 |
| Gain | The share of all positive outcomes captured among the top-ranked fraction. | `src/stats_utils.py`; Notebook 03 |
| Lift | Gain divided by the contacted fraction. Lift=2 means twice the random capture at that point. | `src/stats_utils.py`; Notebook 03 |
| Calibration | Agreement between predicted probabilities and observed rates. A calibrated group predicted at 20% has about 20% positives. | Not currently evaluated in this project |
| Cost per acquisition (CPA) | Assumed cost divided by response rate. If call cost is 1 and response rate is 10%, illustrative CPA is 10 cost units. | Notebook 02 |
| Association | Two recorded quantities vary together; this alone does not show one causes the other. | README; Notebooks 02 and 03 |
| P-value | Under a stated null model, how surprising results at least this extreme would be. It is not the probability that the null is true. | Notebook 03 |
| Sensitivity fit | A second model that changes one modeling choice to see whether a finding moves. | Notebook 03 |
| Baseline rate | The overall positive-outcome share used as a reference for group rates. | Notebook 02 |
