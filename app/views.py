from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
import pandas as pd
import io

from sklearn.model_selection import train_test_split

from app.preprocess import SmartPreprocessor
from app.models import get_classification_models, get_regression_models
from app.tuner import tune_model
from app.evaluator import evaluate_models, select_best_model
from config import settings

router = APIRouter(prefix="/automl", tags=["AutoML"])


@router.post("/train")
async def automl_train(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    feature_columns: str = Form(...),
    model_name: str = Form("auto"),
    use_tuning: bool = Form(True)
):
    df = pd.read_csv(file.file)
    features = feature_columns.split(",")

    X, y = SmartPreprocessor().process(df, target_column, features)

    task_type = "classification" if y.nunique() <= 10 else "regression"

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=settings.TEST_SIZE,
        random_state=settings.RANDOM_STATE
    )

    all_models = (
        get_classification_models()
        if task_type == "classification"
        else get_regression_models()
    )

    trained_models = {}

    if model_name != "auto":
        if model_name not in all_models:
            raise HTTPException(status_code=400, detail="Invalid model name")

        model = all_models[model_name]

        model = (
            tune_model(model, model_name, X_train, y_train, task_type)
            if use_tuning else model.fit(X_train, y_train)
        )

        trained_models[model_name] = model

    else:
        for name, model in all_models.items():
            trained_models[name] = (
                tune_model(model, name, X_train, y_train, task_type)
                if use_tuning else model.fit(X_train, y_train)
            )

    results = evaluate_models(trained_models, X_test, y_test, task_type)
    best_model_name = select_best_model(results, task_type)
    best_model = trained_models[best_model_name]

    output = X_test.copy()
    output["actual_target"] = y_test.values
    output["predicted_target"] = best_model.predict(X_test)
    output["best_model"] = best_model_name
    output["task_type"] = task_type
    output["tuning_used"] = use_tuning
    output["selection_mode"] = "manual" if model_name != "auto" else "automl"

    buffer = io.StringIO()
    output.to_csv(buffer, index=False)
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="text/csv",
        headers={
            "Content-Disposition":
            f"attachment; filename=best_{task_type}_{best_model_name}.csv"
        }
    )
