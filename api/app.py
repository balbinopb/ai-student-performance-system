from enum import Enum
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"
TRAIN_DATA_PATH = BASE_DIR / "dataset" / "processed" / "train.csv"
TARGET_COLUMN = "passed"
FEATURE_COLUMNS = [
    "study_hours_per_week",
    "attendance_percent",
    "assignments_completed",
    "internet_access",
    "final_score",
]


class ModelName(str, Enum):
    xgboost = "xgboost"
    logistic_regression = "logistic_regression"


class StudentPerformanceInput(BaseModel):
    study_hours_per_week: int = Field(..., ge=0, le=168)
    attendance_percent: float = Field(..., ge=0, le=100)
    assignments_completed: int = Field(..., ge=0)
    internet_access: int | bool = Field(...)
    final_score: float = Field(..., ge=0)

    @field_validator("internet_access")
    @classmethod
    def normalize_internet_access(cls, value: int | bool) -> int:
        if isinstance(value, bool):
            return int(value)
        if value in (0, 1):
            return value
        raise ValueError("internet_access must be 0/1 or true/false")


class PredictionResponse(BaseModel):
    model: ModelName
    prediction: int
    label: str
    probability_passed: float | None
    features: dict[str, Any]


app = FastAPI(
    title="Student Performance Prediction API",
    version="1.0.0",
    description="Predicts whether a student passes from preprocessed numeric features.",
)


def _load_model(filename: str) -> Any:
    model_path = MODEL_DIR / filename
    if not model_path.exists():
        raise RuntimeError(f"Model file not found: {model_path}")
    return joblib.load(model_path)


def _load_logistic_scaler() -> StandardScaler:
    if not TRAIN_DATA_PATH.exists():
        raise RuntimeError(f"Training data not found: {TRAIN_DATA_PATH}")

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    missing_columns = [column for column in FEATURE_COLUMNS if column not in train_df.columns]
    if missing_columns:
        raise RuntimeError(f"Training data missing columns: {missing_columns}")

    scaler = StandardScaler()
    scaler.fit(train_df[FEATURE_COLUMNS])
    return scaler


MODELS = {
    ModelName.xgboost: _load_model("xg_boost.pkl"),
    ModelName.logistic_regression: _load_model("logistic_regression.pkl"),
}
LOGISTIC_SCALER = _load_logistic_scaler()


def _to_dataframe(payload: StudentPerformanceInput) -> pd.DataFrame:
    row = payload.model_dump()
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def _preprocess(payload: StudentPerformanceInput, model_name: ModelName) -> Any:
    features = _to_dataframe(payload)

    if model_name == ModelName.logistic_regression:
        return LOGISTIC_SCALER.transform(features)

    return features


def _probability_passed(model: Any, features: pd.DataFrame) -> float | None:
    if not hasattr(model, "predict_proba"):
        return None

    probabilities = model.predict_proba(features)
    if probabilities.shape[1] == 1:
        return float(probabilities[0][0])
    return float(probabilities[0][1])


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "message": "Student Performance Prediction API is running",
        "models": [model.value for model in ModelName],
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "models_loaded": [model.value for model in MODELS],
        "features": FEATURE_COLUMNS,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(
    payload: StudentPerformanceInput,
    model_name: ModelName = Query(default=ModelName.xgboost, alias="model"),
) -> PredictionResponse:
    model = MODELS.get(model_name)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model not available: {model_name}")

    features = _preprocess(payload, model_name)
    prediction = int(model.predict(features)[0])
    probability = _probability_passed(model, features)

    return PredictionResponse(
        model=model_name,
        prediction=prediction,
        label="passed" if prediction == 1 else "not_passed",
        probability_passed=probability,
        features=_to_dataframe(payload).iloc[0].to_dict(),
    )
