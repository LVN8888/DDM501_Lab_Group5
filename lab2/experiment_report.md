# Experiment Report

Generated: 2026-12-30 20:58:41

## 1. Summary

- Total experiments: 10
- Successful: 10
- Failed: 0

## 2. Results Table

| Model | Parameters | RMSE | MAE | Run ID |
|-------|------------|------|-----|--------|
| nmf | `{'n_factors': 100, 'n_epochs': 100}` | 0.9238 | 0.7256 | `af2862c0b16a4f0982066260f4a4c1ce` |
| svd | `{'n_factors': 50, 'n_epochs': 20, 'lr_all': 0.005, 'reg_all': 0.02}` | 0.9348 | 0.7377 | `f4b0c092541f42309badcffd41cd9e97` |
| svd | `{'n_factors': 100, 'n_epochs': 20, 'lr_all': 0.005, 'reg_all': 0.02}` | 0.9352 | 0.7375 | `b0e226c551e7476aa6ddf7b5a2d085d6` |
| svd | `{'n_factors': 150, 'n_epochs': 30, 'lr_all': 0.01, 'reg_all': 0.02}` | 0.9596 | 0.7535 | `e6fa052d26c34ac1b2672348a6d23a2a` |
| svd | `{'n_factors': 100, 'n_epochs': 50, 'lr_all': 0.005, 'reg_all': 0.02}` | 0.9667 | 0.7583 | `e47c9610053f4006ad84f1cec38ec3d7` |
| knn | `{'k': 40, 'sim_options': {'name': 'pearson', 'user_based': True}}` | 1.0150 | 0.8037 | `dc13568e3c6e4284baf9e27f141b6b3a` |
| knn | `{'k': 40, 'sim_options': {'name': 'cosine', 'user_based': True}}` | 1.0194 | 0.8038 | `16c01e5c07764482ac5656c9df39e358` |
| knn | `{'k': 20, 'sim_options': {'name': 'cosine', 'user_based': True}}` | 1.0284 | 0.8099 | `cc7c73be024f465d83736fc3be592fb7` |
| nmf | `{'n_factors': 50, 'n_epochs': 50}` | 1.0294 | 0.7851 | `154b88c0f9b74b429b19850acd301b37` |
| nmf | `{'n_factors': 100, 'n_epochs': 50}` | 1.1017 | 0.8394 | `031cd7fa0eab42d9beb1d0bec9929b47` |

## 3. Best Model

- **Model type:** `nmf`
- **Configuration:** `{'model_type': 'nmf', 'n_factors': 100, 'n_epochs': 100}`
- **RMSE:** 0.9238
- **MAE:** 0.7256
- **Run ID:** `af2862c0b16a4f0982066260f4a4c1ce`

The model is registered in MLflow as `movie-rating-model` version 2, stage Production. It replaced version 1, the SVD model with 50 factors that won an earlier round of 9 experiments. Loading version 2 back from the registry and testing it on the same 20,000 ratings gives the same RMSE, 0.9238.

## 4. Analysis & Recommendations

**Conclusion.** NMF with 100 factors and 100 epochs is the best model, with an RMSE of 0.9238 and an MAE of 0.7256. The best SVD model follows at 0.9348. The number of training epochs matters as much as the choice of algorithm: the same NMF model stopped at 50 epochs is the worst of the 10 runs.

### 4.1 Setup

All runs use MovieLens 100K with the same split: 80,000 ratings for training, 20,000 for testing, seed 42. RMSE decides the ranking because it penalizes large errors more than MAE does.

One split can favor a model by chance, so each configuration was also tested with 5-fold cross-validation (CV). These extra numbers are not in MLflow. They come from `experiments/cross_validate.py`, which takes a little over one minute:

```bash
python -m experiments.cross_validate
```

| Configuration | Train RMSE | Test RMSE | CV RMSE (mean ± std) |
|---|---|---|---|
| NMF, 100 factors, 100 epochs | 0.5891 | **0.9238** | 0.9239 ± 0.0035 |
| SVD, 50 factors, 20 epochs, lr 0.005 | 0.7754 | 0.9348 | 0.9338 ± 0.0043 |
| SVD, 100 factors, 20 epochs, lr 0.005 | 0.6821 | 0.9352 | 0.9350 ± 0.0040 |
| SVD, 150 factors, 30 epochs, lr 0.01 | 0.2453 | 0.9596 | 0.9599 ± 0.0049 |
| SVD, 100 factors, 50 epochs, lr 0.005 | 0.3538 | 0.9667 | 0.9648 ± 0.0052 |
| KNN, k=40, pearson | 0.7553 | 1.0150 | 1.0120 ± 0.0049 |
| KNN, k=40, cosine | 0.8957 | 1.0194 | 1.0171 ± 0.0052 |
| KNN, k=20, cosine | 0.8465 | 1.0284 | 1.0252 ± 0.0042 |
| NMF, 50 factors, 50 epochs | 0.8315 | 1.0294 | 1.0313 ± 0.0053 |
| NMF, 100 factors, 50 epochs | 0.9237 | 1.1017 | 1.1020 ± 0.0053 |
| *Always predict the mean rating, 3.53* | – | 1.1303 | – |

Cross-validation gives the same ranking as the single split.

### 4.2 NMF: it needs more than 50 epochs

The first round of experiments trained NMF for 50 epochs only, and NMF looked like the weakest algorithm. With 100 factors it was barely better than always predicting the mean. This was not overfitting: its *training* error was also higher than with 50 factors (0.9237 against 0.8315), a sign that it had not finished learning. We therefore added a run with 100 epochs.

| NMF | 50 epochs, test RMSE | 100 epochs, test RMSE | 200 epochs, test RMSE |
|---|---|---|---|
| 50 factors | 1.0294 | 0.9350 (follow-up) | – |
| 100 factors | 1.1017 | **0.9238** | 0.9251 (follow-up) |

The follow-up models were trained by `cross_validate.py` only and are not in MLflow.

- **100 epochs are enough.** Training for 200 epochs lowers the training error further but not the test error.
- **The win over SVD is consistent.** NMF beats the best SVD model in all 5 folds, by about 0.01 on average.

### 4.3 SVD: more training makes it worse

- **Epochs.** With 100 factors, going from 20 to 50 epochs lowers the training RMSE from 0.6821 to 0.3538 but raises the test RMSE from 0.9352 to 0.9667. The model memorizes the training ratings.
- **The largest SVD model** (150 factors, 30 epochs, lr 0.01) overfits in the same way. It changes three settings at once, so we cannot say which one matters most.
- **50 or 100 factors.** These two runs are practically tied: their CV means differ by 0.0012, less than the variation between folds.

### 4.4 KNN: it ignores how each user rates

Using 40 neighbors is better than 20, and pearson is slightly better than cosine, but every KNN run stays above 1.0. `KNNBasic` averages the neighbors' raw ratings, although some users rate everything high and others rate everything low. SVD learns this as a bias for each user and each movie.

Three follow-up models support this explanation:

| Follow-up model | Test RMSE | CV RMSE (mean ± std) |
|---|---|---|
| User and movie biases only, no factors | 0.9442 | 0.9436 ± 0.0041 |
| SVD, 50 factors, without biases | 0.9454 | 0.9447 ± 0.0034 |
| KNN corrected for each user's mean, k=40, pearson | 0.9492 | 0.9489 ± 0.0037 |

Correcting for the user's mean lowers the KNN error from 1.0150 to 0.9492. Biases alone already reach 0.9442, only about 0.02 behind the best model.

### 4.5 Where the best model is wrong

| True rating | Test ratings | NMF mean error | NMF RMSE | Best SVD RMSE |
|---|---|---|---|---|
| 1 | 1,254 | +1.60 | 1.76 | 1.86 |
| 2 | 2,335 | +0.96 | 1.13 | 1.21 |
| 3 | 5,315 | +0.29 | 0.64 | 0.64 |
| 4 | 6,914 | −0.32 | 0.61 | 0.57 |
| 5 | 4,182 | −1.00 | 1.14 | 1.13 |

Predictions are pulled toward the average. The model is most accurate for ratings of 3 and 4, but it gives movies that a user rated 1 a score of about 2.6. NMF beats SVD because it is better at recognizing the movies a user dislikes; for ratings of 4 and 5, SVD is slightly more accurate.

NMF also has a small disadvantage: it cannot predict for a user or movie that is missing from the training data. This happened for 36 of the 20,000 test ratings (coverage 99.82%), where it falls back to the mean rating. SVD covers all of them.

### 4.6 Limits

- We added the winning configuration after seeing the first results, and compared all models on the same data that measures the final error. The reported errors are therefore slightly optimistic. A separate validation set would avoid this.
- The split is random, not by time. In real use the model predicts future ratings, which is usually harder.
- RMSE measures the predicted score, not the quality of a top-10 list of recommendations.

### 4.7 Recommendations

1. Use NMF with 100 factors and 100 epochs. It is now in Production.
2. Retrain the same configuration in the weekly Airflow DAG, which currently trains SVD with 100 factors.
3. Use the SVD model, or a fallback such as the movie's average rating, for new users and movies.
4. Next, tune the regularization of NMF (`reg_pu`, `reg_qi`) and SVD (`reg_all`). No run has changed it so far.

## 5. MLflow UI

### All 10 runs, sorted by RMSE

Metrics:

![MLflow table with the metrics of the 10 runs](screenshots/mlflow-runs-metrics.png)

Parameters:

![MLflow table with the parameters of the 10 runs](screenshots/mlflow-runs-params.png)

### Comparison of the metrics

![MLflow charts of coverage and RMSE for the 10 runs](screenshots/mlflow-chart-1.png)

![MLflow charts of MAE and MSE for the 10 runs](screenshots/mlflow-chart-2.png)

![MLflow charts of the number of predictions and MAPE for the 10 runs](screenshots/mlflow-chart-3.png)

### The best run

Parameters and metrics:

![Parameters and metrics of the best run](screenshots/mlflow-best-run-1.png)

Errors by true rating:

![Artifact error_by_rating.png of the best run](screenshots/mlflow-best-run-2.png)

Predictions and errors:

![Artifact prediction_distribution.png of the best run](screenshots/mlflow-best-run-3.png)

### The registered model

![Version 2 of movie-rating-model in Production and version 1 archived](screenshots/mlflow-registry.png)
