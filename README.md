# How Robust Are Classical Classifiers to Training Label Noise?

An experimental study of how increasing symmetric label noise in training data affects the predictive performance and probability estimates of classical machine-learning classifiers.

## Research question

How does increasing symmetric label noise in the training set affect predictive discrimination, classification performance and probability accuracy on clean, unseen observations?

### Hypotheses

- Increasing label noise will generally reduce predictive performance.
- Random Forest and Logistic Regression may degrade differently because of their inductive biases.
- Probability accuracy may deteriorate even when ROC-AUC remains comparatively stable.

These are hypotheses, not established results.

## Experimental design

The experiment uses the Breast Cancer Wisconsin Diagnostic dataset
bundled with scikit-learn. It contains 569 observations, 30 numerical
features and two classes. The positive class is benign.

For each random seed, the experiment:

1. Splits the dataset into 75% training and 25% testing observations,
   using stratification to preserve class proportions.
2. Introduces symmetric label noise into the training set by randomly
   flipping 0%, 10%, 20%, 30% or 40% of its labels.
3. Trains three classifiers on each corrupted training set:
   Dummy Classifier, Logistic Regression and Random Forest.
4. Evaluates each trained model against the original, unmodified
   labels in the test set.
5. Repeats the experiment using 10 random seeds.

The corruption masks are nested within each seed. This means that
observations flipped at a lower noise level are also flipped at
higher noise levels. All three classifiers receive the same
corrupted labels for a given seed and noise level.

The test split changes across repetitions. Since these splits can
overlap, the repetitions should not be treated as fully independent
samples for statistical inference.

## Metrics

All metrics are calculated on the original, unmodified test labels.

The models output a probability for class 1 (benign). A threshold
of 0.5 converts these probabilities into class predictions for
F1 and balanced accuracy.

| Metric | What it measures | Preferred direction |
|---|---|---|
| ROC-AUC | How well the model ranks benign observations above malignant observations across classification thresholds | Higher |
| F1 | Harmonic mean of precision and recall at the 0.5 threshold | Higher |
| Balanced accuracy | Average of sensitivity (recall) and specificity across both classes | Higher |
| Brier score | Mean squared difference between predicted probabilities and actual binary outcomes | Lower |

The underlying definitions are:

- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2 × Precision × Recall / (Precision + Recall)
- Balanced accuracy = (Sensitivity + Specificity) / 2
- Brier score = mean((predicted probability - actual outcome)²)

ROC-AUC uses probability scores directly; it does not depend on
the 0.5 classification threshold. F1 and balanced accuracy do.

The Brier score evaluates the accuracy of probability predictions,
not merely whether the final class prediction is correct.

## Installation and execution

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.experiment --repeats 10
```

Outputs are written to `results/runs.csv`, `results/summary.csv` and `results/performance.png`.

## Results

The table reports the mean and standard deviation across 10 repetitions.
Higher ROC-AUC, F1 and balanced accuracy are better; lower Brier scores
are better.

| Model | Noise | ROC-AUC | F1 | Balanced accuracy | Brier score |
|---|---:|---:|---:|---:|---:|
| Dummy | 0% | 0.500 ± 0.000 | 0.773 ± 0.000 | 0.500 ± 0.000 | 0.233 ± 0.000 |
| Dummy | 10% | 0.500 ± 0.000 | 0.773 ± 0.000 | 0.500 ± 0.000 | 0.234 ± 0.001 |
| Dummy | 20% | 0.500 ± 0.000 | 0.773 ± 0.000 | 0.500 ± 0.000 | 0.237 ± 0.001 |
| Dummy | 30% | 0.500 ± 0.000 | 0.773 ± 0.000 | 0.500 ± 0.000 | 0.240 ± 0.003 |
| Dummy | 40% | 0.500 ± 0.000 | 0.695 ± 0.244 | 0.500 ± 0.000 | 0.245 ± 0.003 |
| Logistic Regression | 0% | 0.996 ± 0.004 | 0.981 ± 0.008 | 0.974 ± 0.012 | 0.019 ± 0.006 |
| Logistic Regression | 10% | 0.991 ± 0.008 | 0.971 ± 0.011 | 0.957 ± 0.020 | 0.048 ± 0.007 |
| Logistic Regression | 20% | 0.985 ± 0.010 | 0.958 ± 0.014 | 0.939 ± 0.024 | 0.083 ± 0.008 |
| Logistic Regression | 30% | 0.958 ± 0.018 | 0.930 ± 0.016 | 0.904 ± 0.018 | 0.128 ± 0.009 |
| Logistic Regression | 40% | 0.872 ± 0.032 | 0.852 ± 0.035 | 0.808 ± 0.044 | 0.186 ± 0.009 |
| Random Forest | 0% | 0.990 ± 0.008 | 0.973 ± 0.010 | 0.962 ± 0.013 | 0.029 ± 0.006 |
| Random Forest | 10% | 0.987 ± 0.009 | 0.972 ± 0.008 | 0.961 ± 0.013 | 0.049 ± 0.006 |
| Random Forest | 20% | 0.984 ± 0.009 | 0.955 ± 0.012 | 0.939 ± 0.018 | 0.081 ± 0.009 |
| Random Forest | 30% | 0.961 ± 0.015 | 0.923 ± 0.019 | 0.898 ± 0.027 | 0.125 ± 0.009 |
| Random Forest | 40% | 0.852 ± 0.035 | 0.811 ± 0.043 | 0.767 ± 0.039 | 0.184 ± 0.012 |

Standard deviation describes variation across repetitions; it is not a confidence interval.

![Model performance under increasing training-label noise](results/performance.png)

### Interpretation

Both trained classifiers show declining predictive performance as
training-label noise increases.

Logistic Regression achieves a ROC-AUC of 0.996 on clean training
labels, falling to 0.872 at 40% noise. Random Forest falls from
0.990 to 0.852 over the same range.

The Brier scores also deteriorate substantially. Logistic Regression
increases from 0.019 to 0.186, while Random Forest increases from
0.029 to 0.184. This indicates that the quality of probability
predictions is affected even at noise levels where ROC-AUC remains
relatively high.

Neither classifier is consistently better across every metric.
At 40% noise, Logistic Regression retains better ROC-AUC, F1 and
balanced accuracy, while Random Forest has a marginally lower
Brier score.

The Dummy Classifier provides a useful baseline. Its ROC-AUC and
balanced accuracy remain at 0.5, despite its relatively high F1
score. This illustrates why relying on a single evaluation metric
can produce misleading conclusions.

These results support the hypothesis that label noise degrades
model performance. However, the experiment uses only one dataset
and one noise-generation procedure, so the findings should not be
generalised to all classification problems.

## Repository structure

```text
src/
    experiment.py
tests/
    test_experiment.py
results/
    runs.csv
    summary.csv
    performance.png
requirements.txt
README.md
.gitignore
```

## Limitations and future work

- **Dataset scope:** The experiment uses only the Breast Cancer Wisconsin Diagnostic dataset (569 observations). Results may differ substantially on larger datasets or problems with different feature structures.
- **Noise assumptions:** Only symmetric label noise is investigated. Real-world errors may be class-dependent or instance-dependent, where some observations are more likely to be mislabeled than others.
- **Fixed hyperparameters:** Model hyperparameters are not tuned separately at each noise level. The experiment therefore compares the chosen model configurations, not necessarily the best achievable performance of each algorithm.
- **Repeated splits:** Each repetition uses a different train-test split. These test sets can overlap, so the reported standard deviations describe variation across runs and should not be interpreted as confidence intervals.
- **Threshold dependence:** F1 and balanced accuracy use a fixed probability threshold of 0.5. Different thresholds could produce different classification results.
- **Probability evaluation:** Brier score measures overall probabilistic prediction accuracy. It does not isolate calibration from other aspects of prediction quality.

### Future extensions

- Evaluate additional datasets with different sizes and feature distributions.
- Compare symmetric, class-dependent and instance-dependent label noise.
- Investigate robust-loss methods and algorithms designed to tolerate label noise.
- Examine calibration using reliability diagrams and calibration metrics.
- Use controlled paired experiments and more rigorous uncertainty estimates.
- Investigate how hyperparameter tuning changes model robustness.

## Provenance and contributions

The experimental design, core implementation, unit tests, and documentation were developed independently. AI tools were used sparingly as a minor assistant for occasional debugging, syntax checks, and minor documentation edits. All experiments, tests, and reported findings (`results/runs.csv`, `results/summary.csv`, and `results/performance.png`) were executed and verified locally.


## Reference

Breast Cancer Wisconsin dataset: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
