from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso
)
from sklearn.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor
)
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)
from sklearn.svm import SVC, SVR


def get_classification_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "knn": KNeighborsClassifier(),
        "svm": SVC(),
        "naive_bayes": GaussianNB(),
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "random_forest": RandomForestClassifier(random_state=42),
    }


def get_regression_models():
    return {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(),
        "lasso": Lasso(),
        "knn_regressor": KNeighborsRegressor(),
        "svr": SVR(),
        "decision_tree_regressor": DecisionTreeRegressor(random_state=42),
        "random_forest_regressor": RandomForestRegressor(random_state=42),
    }
