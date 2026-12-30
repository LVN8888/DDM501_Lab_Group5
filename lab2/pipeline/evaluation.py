"""
Model Evaluation Stage for ML Pipeline.

This module handles:
- Making predictions on test data
- Calculating evaluation metrics
- Logging metrics to MLflow
- Creating evaluation visualizations
"""

import logging
from typing import Any, Dict, List

import mlflow
import numpy as np
import matplotlib.pyplot as plt
from surprise import accuracy

from pipeline.config import ARTIFACTS_DIR

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# Evaluation Functions
# =============================================================================
def evaluate_model(
    model: Any,
    testset: List,
    run_id: str,
    log_to_mlflow: bool = True
) -> Dict[str, float]:
    """
    Evaluate a model on the test set and log the results to its MLflow run.

    Besides RMSE and MAE, the run gets the metrics from
    calculate_additional_metrics() and two plots.

    Args:
        model: Trained Surprise model
        testset: Test set as list of (user, item, rating) tuples
        run_id: ID of the MLflow run that trained the model
        log_to_mlflow: Whether to log metrics and plots to MLflow

    Returns:
        Dictionary with evaluation metrics {'rmse': float, 'mae': float}

    Raises:
        ValueError: If testset is empty

    Example:
        metrics = evaluate_model(model, testset, run_id)
        print(f"RMSE: {metrics['rmse']:.4f}")
    """
    if not testset:
        raise ValueError("Test set is empty")

    logger.info(f"Evaluating model on {len(testset)} ratings...")
    predictions = model.test(testset)

    metrics = {
        "rmse": float(accuracy.rmse(predictions, verbose=False)),
        "mae": float(accuracy.mae(predictions, verbose=False)),
    }

    if log_to_mlflow:
        plots = {
            "prediction_distribution.png": create_prediction_distribution_plot,
            "error_by_rating.png": create_error_by_rating_plot,
        }
        # Resume the training run so params, model and metrics stay together
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({**metrics, **calculate_additional_metrics(predictions)})
            for filename, create_plot in plots.items():
                fig = create_plot(predictions)
                mlflow.log_figure(fig, filename)
                plt.close(fig)

    logger.info(f"Evaluation complete. RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}")
    return metrics


def calculate_additional_metrics(predictions: List) -> Dict[str, float]:
    """
    Calculate evaluation metrics beyond RMSE and MAE.

    Args:
        predictions: List of Surprise Prediction objects

    Returns:
        Dictionary with:
        - mse: mean squared error
        - mape: mean absolute percentage error, in percent. Ratings of 0 are
          left out, and the key is missing if every rating is 0
        - coverage: percentage of pairs the model could predict itself, without
          falling back to the global mean
        - n_predictions: number of predictions

    Raises:
        ValueError: If predictions is empty
    """
    if not predictions:
        raise ValueError("Prediction list is empty")

    actuals = np.array([pred.r_ui for pred in predictions], dtype=float)
    estimated = np.array([pred.est for pred in predictions], dtype=float)
    possible = [not pred.details.get("was_impossible", False) for pred in predictions]

    metrics = {
        "mse": float(np.mean((actuals - estimated) ** 2)),
        "coverage": float(np.mean(possible) * 100),
        "n_predictions": len(predictions),
    }

    non_zero = actuals != 0
    if non_zero.any():
        relative_errors = np.abs(actuals - estimated)[non_zero] / actuals[non_zero]
        metrics["mape"] = float(np.mean(relative_errors) * 100)

    return metrics


# =============================================================================
# Visualization Functions (PROVIDED)
# =============================================================================
def create_prediction_distribution_plot(predictions: List) -> plt.Figure:
    """
    Create a plot showing prediction vs actual rating distribution.
    
    Args:
        predictions: List of Surprise Prediction objects
        
    Returns:
        Matplotlib figure
    """
    actuals = [pred.r_ui for pred in predictions]
    estimated = [pred.est for pred in predictions]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Plot 1: Scatter plot of actual vs predicted
    axes[0].scatter(actuals, estimated, alpha=0.1, s=1)
    axes[0].plot([1, 5], [1, 5], 'r--', label='Perfect prediction')
    axes[0].set_xlabel('Actual Rating')
    axes[0].set_ylabel('Predicted Rating')
    axes[0].set_title('Actual vs Predicted Ratings')
    axes[0].legend()
    
    # Plot 2: Distribution of actual ratings
    axes[1].hist(actuals, bins=20, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Rating')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Distribution of Actual Ratings')
    
    # Plot 3: Distribution of prediction errors
    errors = np.array(estimated) - np.array(actuals)
    axes[2].hist(errors, bins=50, edgecolor='black', alpha=0.7)
    axes[2].axvline(x=0, color='r', linestyle='--')
    axes[2].set_xlabel('Prediction Error')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Distribution of Prediction Errors')
    
    plt.tight_layout()
    return fig


def create_error_by_rating_plot(predictions: List) -> plt.Figure:
    """
    Create a plot showing error distribution by actual rating.
    
    Args:
        predictions: List of Surprise Prediction objects
        
    Returns:
        Matplotlib figure
    """
    # Group predictions by actual rating
    rating_groups = {}
    for pred in predictions:
        rating = round(pred.r_ui)
        if rating not in rating_groups:
            rating_groups[rating] = []
        rating_groups[rating].append(pred.est - pred.r_ui)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ratings = sorted(rating_groups.keys())
    positions = range(len(ratings))
    
    bp = ax.boxplot(
        [rating_groups[r] for r in ratings],
        positions=positions,
        widths=0.6
    )
    
    ax.set_xticklabels([str(r) for r in ratings])
    ax.set_xlabel('Actual Rating')
    ax.set_ylabel('Prediction Error')
    ax.set_title('Prediction Error by Actual Rating')
    ax.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    
    return fig


def save_evaluation_report(metrics: Dict, filepath: str) -> None:
    """
    Save evaluation metrics to a text file.
    
    Args:
        metrics: Dictionary of metrics
        filepath: Path to save the report
    """
    with open(filepath, 'w') as f:
        f.write("Model Evaluation Report\n")
        f.write("=" * 40 + "\n\n")
        
        for name, value in metrics.items():
            if isinstance(value, float):
                f.write(f"{name}: {value:.4f}\n")
            else:
                f.write(f"{name}: {value}\n")
    
    logger.info(f"Evaluation report saved to {filepath}")


# =============================================================================
# Main execution for testing
# =============================================================================
if __name__ == "__main__":
    from pipeline.data_ingestion import load_and_split
    from pipeline.training import setup_mlflow, train_model

    setup_mlflow()
    trainset, testset, _ = load_and_split()
    model, run_id = train_model(trainset, model_type="svd", n_factors=50)
    print(f"Metrics: {evaluate_model(model, testset, run_id)}")
