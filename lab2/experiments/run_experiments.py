"""
Experiment Runner - Run multiple experiments for hyperparameter tuning.

This script runs multiple experiments with different configurations
and logs all results to MLflow for comparison.

Usage:
    python -m experiments.run_experiments
"""

import logging
from typing import Dict, Any, List
from datetime import datetime

import mlflow

from pipeline.config import EXPERIMENT_CONFIGS, MLFLOW_EXPERIMENT_NAME
from pipeline.data_ingestion import load_and_split
from pipeline.training import train_model, setup_mlflow
from pipeline.evaluation import evaluate_model
from pipeline.registry import compare_runs

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Experiment Functions
# =============================================================================
def _build_run_name(model_type: str, params: Dict[str, Any]) -> str:
    """Build a readable MLflow run name from model type and hyperparameters."""
    parts = [model_type]
    for key, value in params.items():
        if isinstance(value, dict):
            parts.extend(f"{k}={v}" for k, v in value.items())
        else:
            parts.append(f"{key}={value}")
    return "_".join(parts)


def run_single_experiment(
    trainset: Any,
    testset: Any,
    config: Dict[str, Any],
    experiment_name: str = MLFLOW_EXPERIMENT_NAME
) -> Dict[str, Any]:
    """
    Run a single experiment with the given configuration.

    Args:
        trainset: Training data
        testset: Test data
        config: Configuration dictionary with model_type and hyperparameters
        experiment_name: Name of the MLflow experiment

    Returns:
        Dictionary with experiment results:
        {
            'config': dict,
            'run_id': str,
            'metrics': dict
        }
    """
    mlflow.set_experiment(experiment_name)

    config_copy = config.copy()
    model_type = config_copy.pop("model_type")
    run_name = _build_run_name(model_type, config_copy)

    # Train model and log params + artifact
    model, run_id = train_model(
        trainset,
        model_type=model_type,
        run_name=run_name,
        **config_copy,
    )

    # Evaluate model and log RMSE/MAE + plots
    metrics = evaluate_model(model, testset, run_id)

    return {
        "config": config,
        "run_id": run_id,
        "metrics": metrics,
    }


def run_all_experiments(
    configs: List[Dict[str, Any]] = EXPERIMENT_CONFIGS,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME
) -> List[Dict[str, Any]]:
    """
    Run all experiments defined in configs.

    Args:
        configs: List of configuration dictionaries
        experiment_name: Name of the MLflow experiment

    Returns:
        List of experiment results
    """
    logger.info(f"Running {len(configs)} experiments in '{experiment_name}'...")

    # Load data once for efficiency and consistent splits
    trainset, testset, _ = load_and_split()

    results = []
    for i, config in enumerate(configs, 1):
        logger.info(f"\nExperiment {i}/{len(configs)}: {config}")
        try:
            result = run_single_experiment(trainset, testset, config, experiment_name)
            results.append(result)
            logger.info(
                f"  RMSE: {result['metrics']['rmse']:.4f}, "
                f"MAE: {result['metrics']['mae']:.4f}"
            )
        except Exception as e:
            logger.error(f"  Failed: {e}")
            results.append({"config": config, "error": str(e)})

    return results


def generate_experiment_report(
    results: List[Dict[str, Any]],
    output_path: str = "experiment_report.md"
) -> str:
    """
    Generate a markdown report from experiment results.

    Args:
        results: List of experiment results
        output_path: Path to save the report

    Returns:
        Report content as string
    """
    successful = [r for r in results if "metrics" in r]
    failed = [r for r in results if "metrics" not in r]

    report = [
        "# Experiment Report",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 1. Summary",
        "",
        f"- Total experiments: {len(results)}",
        f"- Successful: {len(successful)}",
        f"- Failed: {len(failed)}",
        "",
        "## 2. Results Table",
        "",
        "| Model | Parameters | RMSE | MAE | Run ID |",
        "|-------|------------|------|-----|--------|",
    ]

    for r in sorted(
        successful, key=lambda x: x["metrics"].get("rmse", float("inf"))
    ):
        model_type = r["config"].get("model_type", "unknown")
        params = {k: v for k, v in r["config"].items() if k != "model_type"}
        rmse = r["metrics"].get("rmse")
        mae = r["metrics"].get("mae")
        rmse_str = f"{rmse:.4f}" if isinstance(rmse, (int, float)) else "N/A"
        mae_str = f"{mae:.4f}" if isinstance(mae, (int, float)) else "N/A"
        run_id = r.get("run_id", "N/A")
        report.append(
            f"| {model_type} | `{params}` | {rmse_str} | {mae_str} | `{run_id}` |"
        )

    if failed:
        report.extend(["", "### Failed Runs", ""])
        for r in failed:
            report.append(f"- `{r.get('config')}`: {r.get('error', 'unknown error')}")

    if successful:
        best = min(successful, key=lambda x: x["metrics"].get("rmse", float("inf")))
        report.extend([
            "",
            "## 3. Best Model",
            "",
            f"- **Model type:** `{best['config'].get('model_type')}`",
            f"- **Configuration:** `{best['config']}`",
            f"- **RMSE:** {best['metrics']['rmse']:.4f}",
            f"- **MAE:** {best['metrics']['mae']:.4f}",
            f"- **Run ID:** `{best['run_id']}`",
            "",
            "## 4. Analysis & Recommendations",
            "",
            "- Compare SVD, NMF, and KNN runs above and document why the winning",
            "  model generalizes best on MovieLens 100K.",
            "- Register the best run in MLflow Model Registry and verify artifact loading.",
        ])

    content = "\n".join(report) + "\n"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    logger.info(f"Experiment report saved to {output_path}")
    return content


# =============================================================================
# Main Execution
# =============================================================================
def main():
    """Run all experiments and generate report."""
    
    logger.info("=" * 60)
    logger.info("Starting Experiment Runner")
    logger.info("=" * 60)
    
    # Setup MLflow
    setup_mlflow()
    
    # Run experiments
    results = run_all_experiments(
        configs=EXPERIMENT_CONFIGS,
        experiment_name=MLFLOW_EXPERIMENT_NAME
    )
    
    # Generate report
    report = generate_experiment_report(results, "experiment_report.md")
    
    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("Experiment Summary")
    logger.info("=" * 60)
    
    successful = [r for r in results if 'metrics' in r]
    if successful:
        best = min(successful, key=lambda x: x['metrics'].get('rmse', float('inf')))
        logger.info(f"Total experiments: {len(results)}")
        logger.info(f"Successful: {len(successful)}")
        logger.info(f"Best RMSE: {best['metrics']['rmse']:.4f}")
        logger.info(f"Best config: {best['config']}")
    
    # Compare top runs
    logger.info("\nTop 5 runs:")
    top_runs = compare_runs(metric="rmse", top_n=5)
    for i, run in enumerate(top_runs, 1):
        logger.info(f"  {i}. RMSE={run['metrics'].get('rmse', 'N/A'):.4f} - {run['params']}")
    
    logger.info(f"\nReport saved to: experiment_report.md")
    logger.info("View experiments in MLflow UI: http://localhost:5000")
    
    return results


if __name__ == "__main__":
    main()
