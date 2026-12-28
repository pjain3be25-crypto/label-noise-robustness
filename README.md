# How Robust Are Classical Classifiers to Training Label Noise?

A reproducible experimental framework for studying how incorrect training labels affect binary classification and probability estimates.

## Research question

How does increasing symmetric label noise in the training set affect predictive discrimination, classification performance and probability accuracy on clean, unseen observations?

### Hypotheses

- Increasing label noise will generally reduce predictive performance.
- Random Forest and Logistic Regression may degrade differently because of their inductive biases.
- Probability accuracy may deteriorate even when ROC-AUC remains comparatively stable.

These are hypotheses, not established results.

## Experimental design

The experiment uses the Breast Cancer Wisconsin diagnostic dataset bundled with scikit-learn. The positive class is benign. The dataset is used as a public binary classification benchmark, not as a clinical diagnostic system.

For each random seed:

1. Split observations into 75% training and 25% testing, stratified by class.
2. Flip 0%, 10%, 20%, 30% or 40% of the training labels uniformly at random.
3. Fit a prior-probability dummy baseline, Logistic Regression and Random Forest.
4. Evaluate all models on the untouched clean test set.
5. Repeat with different random seeds and aggregate results.

The same corruption ordering is used across noise levels within each seed, and the same corrupted labels are supplied to each model. This makes comparisons paired and isolates the effect of increasing corruption. Test sets vary across seeds; they are not independent replicates because splits can overlap.

## Metrics

| Metric | Interpretation |
|---|---|
| ROC-AUC | Ranking discrimination |
| F1 | Balance of precision and recall at threshold 0.5 |
| Balanced accuracy | Mean sensitivity across classes |
| Brier score | Mean squared probability error; lower is better |

The plot reports mean ± one standard deviation across repeated splits. This is descriptive variability, not a confidence interval.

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

Outputs are written to `results/runs.csv`, `results/summary.csv` and `results/performance.png`. No results are pre-generated; run the experiment before reporting any findings.

## Repository structure

```text
src/experiment.py        Experiment implementation
tests/test_experiment.py  Basic correctness tests
requirements.txt          Dependencies
README.md                 Design and execution guide
```

## Limitations and extensions

- One small tabular dataset limits generalisation.
- Uniform symmetric noise does not capture class-dependent or instance-dependent corruption.
- Hyperparameters are fixed rather than tuned; the goal is a controlled initial comparison.
- Repeated random splits overlap and should not be treated as independent samples for formal inference.
- Future extensions: class-dependent noise, additional datasets, robust-loss methods, calibration curves, paired uncertainty estimates and nested model selection.

## Provenance and contributions

Initial implementation and documentation were prepared with substantial AI assistance. Replace this note with an accurate description of your own contributions after running, reviewing or extending the project. Do not report generated or unexecuted results as observed findings.

## Reference

Breast Cancer Wisconsin dataset: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
