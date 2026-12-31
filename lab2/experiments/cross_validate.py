"""
Extra checks behind the analysis in experiment_report.md.

For every configuration in EXPERIMENT_CONFIGS, and for a few follow-up models,
this script measures the RMSE on the training set and the RMSE of a 5-fold
cross-validation. It also measures a global-mean baseline and the error of the
two best tracked models for each true rating. Nothing is logged to MLflow, so the
experiment keeps only the tracked runs.

Usage:
    python -m experiments.cross_validate
"""

from concurrent.futures import ProcessPoolExecutor
from statistics import mean, stdev
from typing import Any, Dict, List

import numpy as np
from surprise import NMF, SVD, BaselineOnly, KNNWithMeans, accuracy
from surprise.model_selection import KFold

from pipeline.config import EXPERIMENT_CONFIGS, RANDOM_STATE
from pipeline.data_ingestion import load_and_split, load_data
from pipeline.training import get_model_class

N_SPLITS = 5
N_WORKERS = 4

SVD_50 = {"n_factors": 50, "n_epochs": 20, "lr_all": 0.005, "reg_all": 0.02}
PEARSON = {"name": "pearson", "user_based": True}

# Models outside EXPERIMENT_CONFIGS that test the explanations in the report.
FOLLOW_UPS = [
    ("NMF, 50 factors, 100 epochs", NMF, {"n_factors": 50, "n_epochs": 100}),
    ("NMF, 100 factors, 200 epochs", NMF, {"n_factors": 100, "n_epochs": 200}),
    ("SVD, 50 factors, no bias terms", SVD, {**SVD_50, "biased": False}),
    ("Bias terms only", BaselineOnly, {}),
    ("KNN with user means, k=40, pearson", KNNWithMeans,
     {"k": 40, "sim_options": PEARSON}),
]


def tracked_models() -> List[tuple]:
    """Return EXPERIMENT_CONFIGS as (name, model class, parameters)."""
    models = []
    for config in EXPERIMENT_CONFIGS:
        params = {k: v for k, v in config.items() if k != "model_type"}
        name = f"{config['model_type']} {params}"
        models.append((name, get_model_class(config["model_type"]), params))
    return models


def build_model(model_class: Any, params: Dict[str, Any]) -> Any:
    """Create an untrained model with the same seed as train_model."""
    if model_class in (SVD, NMF):
        return model_class(random_state=RANDOM_STATE, **params)
    return model_class(verbose=False, **params)


def check_model(model: tuple) -> Dict[str, Any]:
    """Return the train, test and cross-validation error of one model."""
    name, model_class, params = model
    trainset, testset, _ = load_and_split()
    fitted = build_model(model_class, params).fit(trainset)
    predictions = fitted.test(testset)

    folds = KFold(n_splits=N_SPLITS, random_state=RANDOM_STATE)
    fold_rmse = [
        accuracy.rmse(
            build_model(model_class, params).fit(train).test(test), verbose=False
        )
        for train, test in folds.split(load_data())
    ]
    return {
        "name": name,
        "train": accuracy.rmse(
            fitted.test(trainset.build_testset()), verbose=False
        ),
        "test": accuracy.rmse(predictions, verbose=False),
        "mae": accuracy.mae(predictions, verbose=False),
        "folds": fold_rmse,
        "predictions": [(p.r_ui, p.est) for p in predictions],
    }


def print_results(title: str, results: List[Dict[str, Any]]) -> None:
    """Print the errors of several models, lowest test RMSE first."""
    print(f"\n## {title}\n")
    print("| Model | Train RMSE | Test RMSE | Test MAE | CV mean | CV std | Folds |")
    print("|---|---|---|---|---|---|---|")
    for r in sorted(results, key=lambda r: r["test"]):
        folds = ", ".join(f"{x:.4f}" for x in r["folds"])
        print(
            f"| {r['name']} | {r['train']:.4f} | {r['test']:.4f} | {r['mae']:.4f} "
            f"| {mean(r['folds']):.4f} | {stdev(r['folds']):.4f} | {folds} |"
        )


def print_baseline() -> None:
    """Print the error of always predicting the mean training rating."""
    trainset, testset, _ = load_and_split()
    errors = np.array([trainset.global_mean - r for _, _, r in testset])
    print(
        f"\nGlobal mean ({trainset.global_mean:.2f}): "
        f"RMSE {np.sqrt((errors ** 2).mean()):.4f}, "
        f"MAE {np.abs(errors).mean():.4f}"
    )


def print_error_by_rating(result: Dict[str, Any]) -> None:
    """Print the error of one model for each true rating."""
    print(f"\n## Error by true rating: {result['name']}\n")
    print("| True rating | Test ratings | Mean error | RMSE |")
    print("|---|---|---|---|")
    true, predicted = np.array(result["predictions"]).T
    for rating in np.unique(true):
        errors = (predicted - true)[true == rating]
        print(
            f"| {rating:.0f} | {len(errors)} | {errors.mean():+.2f} "
            f"| {np.sqrt((errors ** 2).mean()):.2f} |"
        )


def main() -> None:
    """Run all checks and print them as markdown tables."""
    load_data()
    tracked = tracked_models()
    with ProcessPoolExecutor(N_WORKERS) as pool:
        results = list(pool.map(check_model, tracked + FOLLOW_UPS))

    print_results("Tracked experiments", results[:len(tracked)])
    print_results("Follow-up models", results[len(tracked):])
    print_baseline()
    for result in sorted(results[:len(tracked)], key=lambda r: r["test"])[:2]:
        print_error_by_rating(result)


if __name__ == "__main__":
    main()
