# Lab 1: Movie Rating Prediction API

REST API that predicts the rating a user would give to a movie. It uses collaborative filtering (SVD from scikit-surprise) trained on MovieLens 100K, is served with FastAPI and runs in Docker.

## Project structure

```
lab1/
├── app/
│   ├── main.py          # FastAPI endpoints
│   ├── model.py         # Loads the model and predicts
│   ├── schemas.py       # Request and response schemas
│   └── config.py        # Settings
├── models/
│   └── svd_model.pkl    # Trained model
├── scripts/
│   └── train_model.py   # Trains and saves the model
├── tests/
│   └── test_api.py      # API tests
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Prerequisites

- Docker with Docker Compose v2, to run the API in a container
- Python 3.10, to run it, train the model or test it outside Docker

Run every command below from the `lab1/` folder.

## Run with Docker

The trained model is already in `models/`, so no training is needed.

```bash
docker compose up -d --build
docker compose ps          # wait until the api service is healthy
docker compose down        # stop
```

The health check passes only when the model is loaded.

## Run locally

```bash
python3.10 -m venv venv
source venv/bin/activate    # Windows: source venv/Scripts/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

## Train the model

```bash
python scripts/train_model.py
```

The first run asks to download MovieLens 100K. Answer `Y`. The script prints the RMSE and MAE of a 5-fold cross-validation, trains on the full dataset and overwrites `models/svd_model.pkl`. A fixed seed (`random_state=42`) makes the training reproducible.

## API

Swagger documentation: http://localhost:8000/docs

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API name, version and links |
| GET | `/health` | Whether the model is loaded |
| GET | `/model/info` | Model type and version |
| POST | `/predict` | Predicted rating for one user and movie |
| POST | `/predict/batch` | Predicted ratings for a list of pairs, in the same order |

### Predict one rating

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"user_id": "196", "movie_id": "242"}'
```

The response has `user_id`, `movie_id`, `predicted_rating` (1.0 to 5.0) and `model_version`. Both IDs are non-empty strings. An unknown user or movie still gets a rating, estimated from the averages the model learned.

### Predict several ratings

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"predictions": [{"user_id": "196", "movie_id": "242"}, {"user_id": "186", "movie_id": "302"}]}'
```

The response has `predictions` and `total_count`.

### Errors

| Status | When |
|---|---|
| 422 | A field is missing, empty or not a string |
| 500 | The prediction failed; `detail` gives the reason |
| 503 | The model is not loaded |

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_PATH` | `models/svd_model.pkl` | Model file to load |
| `MODEL_VERSION` | `1.0.0` | Version reported in predictions |

## Tests

```bash
pytest
pytest --cov=app --cov-report=html    # coverage report in htmlcov/
```

The tests load `models/svd_model.pkl`, so the file must exist.
