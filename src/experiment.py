
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NOISE_LEVELS = (0.0, 0.1, 0.2, 0.3, 0.4)
METRICS = ('roc_auc', 'f1', 'balanced_accuracy', 'brier')


def corrupt_labels(y, fraction, flip_order):
    if not 0 <= fraction <= 1:
        raise ValueError("Noise fraction must be between 0 and 1.")

    noisy = y.copy()
    count = int(len(y) * fraction)

    indices = flip_order[:count]
    noisy[indices] = 1 - noisy[indices]

    return noisy

def make_models(seed):
    return {
        'Dummy': DummyClassifier(strategy='prior'),
        'Logistic regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)),
        'Random forest': RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1),
    }


def evaluate(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)
    return {
        'roc_auc': roc_auc_score(y_true, probabilities),
        'f1': f1_score(y_true, predictions, zero_division=0),
        'balanced_accuracy': balanced_accuracy_score(y_true, predictions),
        'brier': brier_score_loss(y_true, probabilities),
    }


def run(repeats):
    data = load_breast_cancer()
    X, y = data.data, data.target
    rows = []
    for seed in range(repeats):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=seed
        )
        rng = np.random.default_rng(seed)
        ordering = rng.permutation(len(y_train))
        for level in NOISE_LEVELS:
            noisy_y = corrupt_labels(y_train, level, ordering)
            for name, model in make_models(seed).items():
                model.fit(X_train, noisy_y)

                positive_index = np.where(model.classes_ == 1)[0][0]
                probabilities = model.predict_proba(X_test)[:, positive_index]

                scores = evaluate(y_test, probabilities)

                rows.append({
                    'seed': seed,
                    'noise': level,
                    'model': name,
                    **scores
                })
    return pd.DataFrame(rows)


def plot(summary, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, metric in zip(axes.flat, METRICS):
        for name, group in summary.groupby('model', sort=False):
            x = group.noise.to_numpy()
            mean = group[(metric, 'mean')].to_numpy()
            std = group[(metric, 'std')].fillna(0).to_numpy()
            ax.plot(x, mean, marker='o', label=name)
            ax.fill_between(x, mean-std, mean+std, alpha=0.15)
        ax.set(title=metric.replace('_', ' ').upper(), xlabel='Fraction of training labels flipped')
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    raw = run(args.repeats)
    raw.to_csv(args.output / 'runs.csv', index=False)
    summary = raw.groupby(['model', 'noise'])[list(METRICS)].agg(['mean', 'std']).reset_index()
    summary.to_csv(args.output / 'summary.csv', index=False)
    plot(summary, args.output / 'performance.png')


if __name__ == '__main__':
    main()
