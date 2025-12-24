from sklearn.model_selection import GridSearchCV
import numpy as np


def tune_model(model, model_name, X, y, task_type):
    param_grids = {
        "logistic_regression": {"C": [0.1, 1, 10]},
        "knn": {"n_neighbors": [3, 5, 7]},
        "svm": {"C": [0.1, 1], "kernel": ["linear", "rbf"]},
        "decision_tree": {"max_depth": [None, 10, 20]},
        "random_forest": {"n_estimators": [50, 100]},

        "ridge": {"alpha": [0.1, 1, 10]},
              "lasso": {"alpha": [0.01, 0.1, 1]},
        "knn_regressor": {"n_neighbors": [3, 5, 7]},
        "svr": {"C": [0.1, 1], "kernel": ["linear", "rbf"]},
        "decision_tree_regressor": {"max_depth": [None, 10, 20]},
        "random_forest_regressor": {"n_estimators": [50, 100]},
    }

    if model_name not in param_grids:
        model.fit(X, y)
        return model

    scoring = "f1_weighted" if task_type == "classification" else "r2"

    cv = 3 if task_type == "classification" else 5

    grid = GridSearchCV(
        model,
        param_grids[model_name],
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    grid.fit(X, y)
    return grid.best_estimator_
