# Experiment Report

Generated: 2026-12-30 20:35:36

## 1. Summary

- Total experiments: 9
- Successful: 9
- Failed: 0

## 2. Results Table

| Model | Parameters | RMSE | MAE | Run ID |
|-------|------------|------|-----|--------|
| svd | `{'n_factors': 50, 'n_epochs': 20, 'lr_all': 0.005, 'reg_all': 0.02}` | 0.9348 | 0.7377 | `6cc035d5d216452f8edbd375cb81c511` |
| svd | `{'n_factors': 100, 'n_epochs': 20, 'lr_all': 0.005, 'reg_all': 0.02}` | 0.9352 | 0.7375 | `48f83a025fc04dc59bec0f3027043900` |
| svd | `{'n_factors': 150, 'n_epochs': 30, 'lr_all': 0.01, 'reg_all': 0.02}` | 0.9596 | 0.7535 | `63ef769ede2a4a6990817b0966033b15` |
| svd | `{'n_factors': 100, 'n_epochs': 50, 'lr_all': 0.005, 'reg_all': 0.02}` | 0.9667 | 0.7583 | `c443b9dbad174cbf94a2b41d179b6581` |
| knn | `{'k': 40, 'sim_options': {'name': 'pearson', 'user_based': True}}` | 1.0150 | 0.8037 | `686b4034e95b44cd95d3fba2e1c4ca0a` |
| knn | `{'k': 40, 'sim_options': {'name': 'cosine', 'user_based': True}}` | 1.0194 | 0.8038 | `49f4abd66f064fbba788be09d9170416` |
| knn | `{'k': 20, 'sim_options': {'name': 'cosine', 'user_based': True}}` | 1.0284 | 0.8099 | `a38c2f06057d497ca325402e3fb9c4d4` |
| nmf | `{'n_factors': 50, 'n_epochs': 50}` | 1.0294 | 0.7851 | `c12e03d4183448bb9fd20c6a04068a40` |
| nmf | `{'n_factors': 100, 'n_epochs': 50}` | 1.1017 | 0.8394 | `625777e8205d4cdcb905e59f00fe46d9` |

## 3. Best Model

- **Model type:** `svd`
- **Configuration:** `{'model_type': 'svd', 'n_factors': 50, 'n_epochs': 20, 'lr_all': 0.005, 'reg_all': 0.02}`
- **RMSE:** 0.9348
- **MAE:** 0.7377
- **Run ID:** `6cc035d5d216452f8edbd375cb81c511`

The model is registered in MLflow as `movie-rating-model` version 1, stage Production. Loading it back from the registry and testing it on the same 20,000 ratings gives the same RMSE, 0.9348.

## 4. Analysis & Recommendations

**Conclusion.** SVD with 50 factors and 20 epochs is the best of the 9 tracked runs. A follow-up check shows that NMF was stopped too early: with 100 factors and 100 epochs instead of 50, it reaches an RMSE of 0.9238 and beats this SVD model. It should be tracked and compared before the group settles on a final model.

### 4.1 Setup

All runs use MovieLens 100K with the same split: 80,000 ratings for training, 20,000 for testing, seed 42. RMSE decides the ranking because it penalizes large errors more than MAE does.

One split can favor a model by chance, so each configuration was also tested with 5-fold cross-validation (CV). These extra numbers are not in MLflow. They come from `experiments/cross_validate.py`, which takes about one minute:

```bash
python -m experiments.cross_validate
```

| Configuration | Train RMSE | Test RMSE | CV RMSE (mean ± std) |
|---|---|---|---|
| SVD, 50 factors, 20 epochs, lr 0.005 | 0.7754 | **0.9348** | 0.9338 ± 0.0043 |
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

### 4.2 SVD: more training makes it worse

- **Epochs.** With 100 factors, going from 20 to 50 epochs lowers the training RMSE from 0.6821 to 0.3538 but raises the test RMSE from 0.9352 to 0.9667. The model memorizes the training ratings.
- **The largest SVD model** (150 factors, 30 epochs, lr 0.01) overfits in the same way. It changes three settings at once, so we cannot say which one matters most.
- **50 or 100 factors.** The two best runs are practically tied: their CV means differ by 0.0012, less than the variation between folds. We prefer 50 factors because the model is smaller (3.3 MB instead of 4.3 MB) with no loss of accuracy.

### 4.3 KNN: it ignores how each user rates

Using 40 neighbors is better than 20, and pearson is slightly better than cosine, but every KNN run stays above 1.0. `KNNBasic` averages the neighbors' raw ratings, although some users rate everything high and others rate everything low. SVD learns this as a bias for each user and each movie.

Three follow-up models support this explanation:

| Follow-up model | Test RMSE | CV RMSE (mean ± std) |
|---|---|---|
| User and movie biases only, no factors | 0.9442 | 0.9436 ± 0.0041 |
| SVD, 50 factors, without biases | 0.9454 | 0.9447 ± 0.0034 |
| KNN corrected for each user's mean, k=40, pearson | 0.9492 | 0.9489 ± 0.0037 |

Correcting for the user's mean lowers the KNN error from 1.0150 to 0.9492. Biases alone already reach 0.9442, so the 50 factors of the best SVD model improve on them by only about 0.01. Without biases, the same SVD model loses that advantage.

### 4.4 NMF: it was stopped too early

NMF with 100 factors is the worst run, barely better than always predicting the mean. This is not overfitting: its *training* error is also higher than with 50 factors (0.9237 against 0.8315). Doubling the epochs confirms that it had not finished learning:

| NMF | 50 epochs, test RMSE | 100 epochs, test RMSE | 100 epochs, CV RMSE |
|---|---|---|---|
| 50 factors | 1.0294 | 0.9350 | 0.9373 ± 0.0034 |
| 100 factors | 1.1017 | **0.9238** | 0.9239 ± 0.0035 |

NMF with 100 factors and 100 epochs has a lower RMSE than the best SVD model in all 5 folds, by about 0.01 on average. The 9 tracked runs therefore show which *configuration* won, not that SVD is a better algorithm than NMF for this data.

### 4.5 Where the best model is wrong

| True rating | Test ratings | Mean error | RMSE |
|---|---|---|---|
| 1 | 1,254 | +1.72 | 1.86 |
| 2 | 2,335 | +1.07 | 1.21 |
| 3 | 5,315 | +0.36 | 0.64 |
| 4 | 6,914 | −0.30 | 0.57 |
| 5 | 4,182 | −1.01 | 1.13 |

Predictions are pulled toward the average. The model is reliable for ratings of 3 and 4, but it gives movies that a user rated 1 a score of about 2.7. It is weakest at recognizing what a user will strongly dislike.

### 4.6 Limits

- The hyperparameters were compared on the same data that measures the final error, so the reported errors are slightly optimistic. A separate validation set would avoid this.
- The split is random, not by time. In real use the model predicts future ratings, which is usually harder.
- RMSE measures the predicted score, not the quality of a top-10 list of recommendations.

### 4.7 Recommendations

1. Keep SVD with 50 factors and 20 epochs in Production for now. It is the best tracked run.
2. Add NMF with 100 factors and 100 epochs to `EXPERIMENT_CONFIGS`, run the experiments again, and register it if it still wins.
3. For SVD, try stronger regularization (`reg_all`) before adding factors or epochs. All four runs use 0.02.

## 5. MLflow UI

**All 9 runs, sorted by RMSE**

![MLflow table of the 9 runs sorted by RMSE](screenshots/mlflow-runs.png)

**Comparison of the metrics**

![MLflow charts of coverage, RMSE and MAE for the 9 runs](screenshots/mlflow-chart-1.png)

![MLflow charts of MSE, number of predictions and MAPE for the 9 runs](screenshots/mlflow-chart-2.png)

**The best run: parameters, metrics and artifacts**

![Best run in MLflow with the plot of errors by true rating](screenshots/mlflow-best-run-1.png)

![Best run in MLflow with the plots of predictions and errors](screenshots/mlflow-best-run-2.png)

**The registered model in Production**

![Version 1 of movie-rating-model in the Production stage](screenshots/mlflow-registry.png)
