"""
Model Training Stage for ML Pipeline.

This module handles:
- Model initialization
- Model training
- MLflow experiment tracking
"""

import logging
import pickle
from typing import Any, Dict, Tuple, Optional

import mlflow
from surprise import SVD, NMF, KNNBasic

from pipeline.config import (
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
    MODEL_CONFIGS,
    MODELS_DIR,
    RANDOM_STATE,
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =============================================================================
# Model Classes Registry
# =============================================================================
MODEL_CLASSES = {
    "svd": SVD,
    "nmf": NMF,
    "knn": KNNBasic,
}


def setup_mlflow(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME
) -> None:
    """
    Setup MLflow tracking.
    
    Args:
        tracking_uri: MLflow tracking server URI
        experiment_name: Name of the experiment
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    logger.info(f"MLflow configured: URI={tracking_uri}, Experiment={experiment_name}")


# =============================================================================
# Model Training Functions
# =============================================================================
def get_model_class(model_type: str):
    """
    Get the model class for a given model type.

    Args:
        model_type: Type of model ('svd', 'nmf', 'knn')

    Returns:
        Model class from Surprise library

    Raises:
        ValueError: If model_type is not supported
    """
    if model_type not in MODEL_CLASSES:
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Supported types: {list(MODEL_CLASSES.keys())}"
        )
    return MODEL_CLASSES[model_type]


def train_model(
    trainset: Any,
    model_type: str = "svd",
    run_name: Optional[str] = None,
    **model_params
) -> Tuple[Any, str]:
    """
    Train a recommendation model and log to MLflow.

    Args:
        trainset: Surprise trainset object
        model_type: Type of model ('svd', 'nmf', 'knn')
        run_name: Optional name for the MLflow run
        **model_params: Model hyperparameters

    Returns:
        Tuple of (trained_model, run_id)

    Raises:
        ValueError: If model_type is not supported

    Example:
        model, run_id = train_model(
            trainset,
            model_type='svd',
            n_factors=100,
            n_epochs=20
        )
    """
    model_class = get_model_class(model_type)

    # Ensure reproducibility for stochastic matrix factorization models
    params = dict(model_params)
    if model_type in ("svd", "nmf"):
        params.setdefault("random_state", RANDOM_STATE)

    with mlflow.start_run(run_name=run_name):
        # Log model type and all hyperparameters
        mlflow.log_param("model_type", model_type)
        for key, value in params.items():
            mlflow.log_param(key, value)

        # Initialize and train model
        model = model_class(**params)
        logger.info(f"Training {model_type} model with params={params}...")
        model.fit(trainset)

        # Save model locally and log under artifact_path="model"
        # so pipeline/registry.py can load it consistently
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / f"model_{model_type}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        mlflow.log_artifact(str(model_path), artifact_path="model")

        run_id = mlflow.active_run().info.run_id
        logger.info(f"Training complete. Run ID: {run_id}")

        return model, run_id


def train_with_config(trainset: Any, config: Dict[str, Any]) -> Tuple[Any, str]:
    """
    Train model using a configuration dictionary.

    Args:
        trainset: Surprise trainset object
        config: Configuration dictionary with model_type and hyperparameters

    Returns:
        Tuple of (trained_model, run_id)

    Example:
        config = {"model_type": "svd", "n_factors": 100, "n_epochs": 20}
        model, run_id = train_with_config(trainset, config)
    """
    config_copy = config.copy()
    if "model_type" not in config_copy:
        raise ValueError("Configuration dictionary must contain 'model_type'")
    model_type = config_copy.pop("model_type")
    return train_model(trainset, model_type=model_type, **config_copy)


# =============================================================================
# Helper functions (PROVIDED)
# =============================================================================
def get_default_params(model_type: str) -> Dict[str, Any]:
    """
    Get default parameters for a model type.
    
    Args:
        model_type: Type of model
        
    Returns:
        Dictionary of default parameters
    """
    return MODEL_CONFIGS.get(model_type, {})


def list_available_models() -> list:
    """
    List all available model types.
    
    Returns:
        List of model type names
    """
    return list(MODEL_CLASSES.keys())


# =============================================================================
# Main execution for testing
# =============================================================================
if __name__ == "__main__":
    from pipeline.data_ingestion import load_and_split
    
    print("Testing Training Module")
    print("=" * 50)
    
    # Setup MLflow
    setup_mlflow()
    
    # Load data
    trainset, testset, _ = load_and_split()
    
    # Test training (uncomment after implementing)
    # model, run_id = train_model(
    #     trainset,
    #     model_type="svd",
    #     run_name="test_run",
    #     n_factors=50,
    #     n_epochs=10
    # )
    # print(f"Model trained. Run ID: {run_id}")
    
    print("\nAvailable models:", list_available_models())
    print("Default SVD params:", get_default_params("svd"))
