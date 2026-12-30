# Lab 2: ML Pipeline & Experiment Tracking

Training pipeline for the movie rating model from Lab 1. It trains on MovieLens 100K, records every run in MLflow, registers the best model, and is retrained every week by Airflow.

## How it works

| Stage | Code | What it does |
|---|---|---|
| Load data | `pipeline/data_ingestion.py` | Loads MovieLens 100K and splits it 80/20 with a fixed seed |
| Preprocess | `pipeline/preprocessing.py` | Validates the data and reports its statistics |
| Train | `pipeline/training.py` | Trains SVD, NMF or KNN, logs the parameters and the model to MLflow |
| Evaluate | `pipeline/evaluation.py` | Logs RMSE, MAE, MSE, MAPE, coverage and two plots to the same MLflow run |
| Register | `pipeline/registry.py` | Registers the run with the lowest RMSE as `movie-rating-model`, moves it to Production and archives the previous Production version |

`docker compose` starts these services:

| Service | Address | Role |
|---|---|---|
| `mlflow` | http://localhost:5000 | Tracking server and model registry |
| `airflow-webserver` | http://localhost:8080 | Airflow UI |
| `airflow-scheduler` | – | Schedules the DAG and runs its tasks |
| `postgres` | – | Airflow database |
| `airflow-init` | – | Creates the tables and the admin user, then exits |

## Project structure

```
lab2/
├── pipeline/               # The stages above, config.py and run_pipeline.py
├── dags/
│   └── ml_training_dag.py  # Weekly Airflow DAG
├── experiments/
│   ├── run_experiments.py  # Compares the configurations in pipeline/config.py
│   └── cross_validate.py   # Extra checks used in the analysis of the report
├── scripts/
│   └── setup_mlflow.py     # Checks the connection to MLflow and logs a test run
├── tests/
├── experiment_report.md    # Results and analysis of the 10 experiments
├── screenshots/            # MLflow UI, shown in the report
├── docker-compose.yml      # MLflow, Airflow and PostgreSQL
├── Dockerfile.airflow      # Airflow image with the ML libraries
├── .env.example            # Template for .env
└── requirements.txt        # Libraries for running outside Docker
```

## Prerequisites

- Docker with Docker Compose v2, and at least 4 GB of memory for Docker
- Python 3.10, to run the pipeline, the experiments and the tests outside Docker

## Setup

Run every command from the `lab2/` folder.

**1. Create `.env`** with the two Airflow keys. On Windows, use Git Bash.

```bash
cat > .env <<EOF
AIRFLOW_FERNET_KEY=$(openssl rand -base64 32 | tr '+/' '-_')
AIRFLOW_SECRET_KEY=$(openssl rand -hex 32)
EOF
```

**2. Start the services.** The first start builds the Airflow image and takes several minutes.

```bash
docker compose up -d --build
docker compose ps
```

Wait until `mlflow`, `postgres`, `airflow-webserver` and `airflow-scheduler` are all `healthy`.

**3. Install the Python libraries.**

```bash
python3.10 -m venv venv
source venv/bin/activate    # Windows: source venv/Scripts/activate
pip install -r requirements.txt
```

## Usage

### Run the pipeline once

```bash
python -m pipeline.run_pipeline
python -m pipeline.run_pipeline --model-type nmf --n-factors 50 --n-epochs 50
python -m pipeline.run_pipeline --register    # also register the best model
```

The first run asks to download the dataset. Answer `Y`.

### Run the experiments

```bash
python -m experiments.run_experiments
```

This trains the 10 configurations in `EXPERIMENT_CONFIGS` and writes `experiment_report.md`. To compare the runs, open http://localhost:5000, choose the `movie-rating-prediction` experiment, select the runs and click **Compare**.

The results and their analysis are in [experiment_report.md](experiment_report.md). Running the experiments again overwrites this file, including the analysis, so commit or copy it first.

### Run the Airflow DAG

1. Open http://localhost:8080 and log in with `admin` / `admin`.
2. Turn on `movie_rating_training`. Airflow immediately runs it for the past week, then every Sunday at 00:00 UTC.
3. To run it at any other time, click **Trigger DAG**.

```
load_data → preprocess_data → train_model → evaluate_model → decide_registration
    → register_model or skip_registration → cleanup
```

`decide_registration` continues to `register_model` only if the RMSE of the new run is below 1.0. `register_model` then registers the best run of the whole experiment, which may be an earlier one. One of the two branches is always shown as skipped.

The same from the command line:

```bash
docker compose exec airflow-scheduler airflow dags unpause movie_rating_training
docker compose exec airflow-scheduler airflow dags trigger movie_rating_training
```

### Run the tests

```bash
pytest
```

### Stop

```bash
docker compose down       # keeps the runs, the models and the Airflow history
docker compose down -v    # also deletes the MLflow and Airflow databases
```

Model files and plots stay in `mlruns/`. After `down -v`, delete that folder too.

## Configuration

| Variable | Default | Where to set it |
|---|---|---|
| `AIRFLOW_FERNET_KEY`, `AIRFLOW_SECRET_KEY` | none, required | `.env` |
| `MLFLOW_PORT`, `AIRFLOW_PORT` | `5000`, `8080` | `.env` |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | Shell, for commands outside Docker |
| `MLFLOW_EXPERIMENT_NAME` | `movie-rating-prediction` | Shell, for commands outside Docker |

Models, hyperparameters and the test size are in `pipeline/config.py`.

## Troubleshooting

**`create .env first`**: `.env` is missing or a key in it is empty. See step 1 of the setup.

**Port 5000 is already in use**: on macOS this is often AirPlay Receiver. Turn it off, or use another port:

```bash
echo "MLFLOW_PORT=5001" >> .env
docker compose up -d
export MLFLOW_TRACKING_URI=http://localhost:5001
```

**A service does not become healthy**: read its log, for example `docker compose logs airflow-scheduler`.

**The DAG is missing or has an import error**:

```bash
docker compose exec airflow-scheduler airflow dags list-import-errors
```

Code in `dags/` and `pipeline/` is mounted, so changes apply without a rebuild. Rebuild with `docker compose up -d --build` only after changing `Dockerfile.airflow`.
