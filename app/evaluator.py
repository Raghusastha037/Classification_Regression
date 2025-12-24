from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, mean_absolute_error,
    mean_squared_error, r2_score
)
import math


def evaluate_models(models, X, y, task_type):
    results = {}

    for name, model in models.items():
        preds = model.predict(X)

        if task_type == "classification":
            results[name] = {
                "accuracy": round(accuracy_score(y, preds), 4),
                "precision": round(precision_score(y, preds, average="weighted"), 4),
                "recall": round(recall_score(y, preds, average="weighted"), 4),
                "f1_score": round(f1_score(y, preds, average="weighted"), 4),
            }
        else:
            mse = mean_squared_error(y, preds)
            results[name] = {
                "mae": round(mean_absolute_error(y, preds), 4),
                "rmse": round(math.sqrt(mse), 4),
                "r2": round(r2_score(y, preds), 4),
            }

    return results


def select_best_model(results, task_type):
    metric = "f1_score" if task_type == "classification" else "r2"
    return max(results, key=lambda x: results[x][metric])
