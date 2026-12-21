# Experiment notes

See [the complete run log](../results/experiment_log.txt) for timestamps and numerical results. The latest run includes evaluation, costs, knn_check, cv, predictions, oof and split. Row numbers start at zero. Fold -1 identifies the test set.

## Data checks

The source checksum matched. The 3,150 rows contain 13 inputs and one target with no missing values. There are 2,655 stays and 495 departures. A majority classifier could reach 84.29% accuracy while missing every departure.

Of 465 rows in repeated sets, 300 are additional copies. Ignoring the label gives 314 additional input matches. Fourteen groups have conflicting labels. We kept every row. Age values 15, 25, 30, 45 and 55 map to groups 1–5 with counts 123, 1,037, 1,425, 395 and 170.

The 1.5 IQR rule flagged 47 call failure values, 282 subscription lengths, 200 usage durations, 129 call counts, 368 SMS counts, 77 distinct number counts and 116 customer values. These flags may overlap. Heavy use can be genuine, so we retained the observations.

## Validation and selection

Seed 42 produced 2,521 development rows and 629 test rows with no overlapping input groups. Five validation folds used median imputation and optional standardization. We compared 57 configurations. Training and validation F1 use default thresholds. The other metrics use pooled out-of-fold scores and a threshold selected for each configuration. SVM uses its decision function. Using the same folds for selection and tuning can make validation results optimistic.

- The majority baseline cost 1,985 units. An infinite threshold predicts no departures.
- At K=5, scaling raised validation F1 from 0.428 to 0.803. Large units such as seconds can dominate raw distances. K=1 showed overfitting with training and validation F1 of 0.963 and 0.804. K=101 smoothed away useful differences and underfit at 0.551 and 0.532.
- NumPy and library KNN agreed on all 2,521 decisions at K=5. Seven scores differed where the fifth and sixth distances tied. NumPy uses stable row order.
- Dropping Age Group avoids counting age twice in distance calculations. The best 12-input cost was 243. The best 13-input cost was 221. See cv for matched parameter comparisons.
- A lost subscription may cost several months of revenue. We assumed one missed departure costs five extra calls. This is a classroom assumption. Equal costs gave a threshold of 0.38539 with 73 false positives and 43 misses. The 5-to-1 ratio gave 0.20833 with 151 false positives and 14 misses. The program uses the full threshold.

## Holdout and robustness

Random Forest won with 120 trees, unlimited depth and all 13 inputs. The clean holdout had 499 TN, 32 FP, 2 FN and 96 TP. Precision was 0.750, recall 0.980, F1 0.850 and ROC-AUC 0.989. Cost was 42 units.

Randomly hiding 10% of cells reduced F1 to 0.776. Gaussian noise at 10% of each development standard deviation for seconds, calls and SMS gave 0.783. Reducing these three inputs by 40% gave 0.739 and 59 false alarms. These simulations keep the labels fixed. Missing Status increased missed departures to 23. Missing Customer Value increased false alarms to 47. The CSV cannot verify each input timestamp or the Customer Value formula. Generalization to other providers remains untested.

## Implementation checks and failures

The initial training attempt started before joblib finished installing. Training succeeded on Python 3.12.10 with joblib 1.5.3. The local environment with joblib 1.6.0 reproduced the saved scores. Tkinter matched rows 5, 22, 76 and 101 and rejected empty and NaN inputs.

Codex combined the result tables into one log. Extra Windows line endings initially broke plotting. Setting the line terminator fixed the issue. After the English rewrite and training refactor, a temporary run reproduced all seven result tables and passed the plotting and interface checks. The original model and run log remained unchanged.

The saved pipeline reproduced all holdout scores. The previous interface passed four row checks, automatic age grouping, threshold and performance checks. The CMD launcher passed a local server health check.

## Project cleanup and reproducibility check

The submitted archive contained a Windows-specific virtual environment, a desktop shortcut, a second Tkinter application, duplicate training and test CSV exports, and a pre-trained model. The raw dataset and the instructor PDF are byte-for-byte unchanged. The exported train/test CSVs exactly matched the row assignments in the original experiment log; data/split.csv now preserves those assignments without storing duplicate copies of the dataset.

Re-trained the original validation-selected configuration using Python 3.12, NumPy 2.3.5, pandas 2.2.3, Scikit-learn 1.8.0 and joblib 1.5.3. All seven original result tables (split, KNN check, model comparison, threshold costs, out-of-fold scores, predictions and evaluation) matched the reproduction within floating-point tolerance. Accuracy is now also recorded. The holdout contains 629 observations, and the development set contains 2,521. The reproduced winner is Random Forest with 120 trees, no depth limit and a threshold of 0.20833333333333334.

| Holdout measure | Value |
|---|---:|
| Accuracy | 0.945946 |
| Precision | 0.750000 |
| Recall | 0.979592 |
| F1 | 0.849558 |
| ROC-AUC | 0.989325 |
| True negatives / false positives | 499 / 32 |
| False negatives / true positives | 2 / 96 |

Training and plot generation completed. Automated interface tests submitted four fixed holdout rows of both predicted classes, checked the saved threshold and scores, checked the model performance metrics and automatic Age Group value, and verified that the uncalibrated-score caption appears only after prediction.

The existing holdout had already been evaluated before this review; the new run is a reproduction, not a new independently sealed test. No parameters or feature choices were changed in response to holdout results. The Windows batch launcher was reviewed but cannot be executed in this Linux testing environment. This copy excludes Git history. No earlier student commits were supplied. The technical report, actual individual contribution statement and practical defense remain separate student deliverables.


## Flask interface

Codex updated the launcher, dependencies and interface tests for Flask. The saved model and split remain unchanged.
