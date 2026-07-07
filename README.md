# AI Student Performance System

This project predicts whether a student will pass or not using machine learning models trained on student performance data.

## Project Overview

The repository contains:

- Data files in `/dataset`
- ML workflow notebooks in `/notebooks`
- A FastAPI inference service in `/api/app.py`
- Container setup in `/Dockerfile`

The API supports two models:

- `xgboost`
- `logistic_regression`

## Repository Structure

```text
.
├── api/
│   └── app.py
├── dataset/
│   ├── processed/
│   │   ├── train.csv
│   │   └── test.csv
│   └── student_performance_dataset.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_logistic_regression.ipynb
│   └── 04_xgboost.ipynb
├── Dockerfile
└── requirements.txt
```

## Requirements

- Python 3.11+
- Dependencies from `requirements.txt`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the API Locally

From the repository root:

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Open:

- Swagger docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

## Running with Docker

Build and run:

```bash
docker build -t ai-student-performance-system .
docker run --rm -p 8000:8000 ai-student-performance-system
```

## API Endpoints

- `GET /` - Service info and available models
- `GET /health` - Health status, loaded models, and features
- `POST /predict` - Prediction endpoint

### Prediction Request Body

```json
{
  "study_hours_per_week": 12,
  "attendance_percent": 90,
  "assignments_completed": 8,
  "internet_access": 1,
  "final_score": 78
}
```

### Prediction Example

```bash
curl -X POST "http://localhost:8000/predict?model=xgboost" \
  -H "Content-Type: application/json" \
  -d '{
    "study_hours_per_week": 12,
    "attendance_percent": 90,
    "assignments_completed": 8,
    "internet_access": 1,
    "final_score": 78
  }'
```

## Notes

- The API expects trained model files in `/models`:
  - `xg_boost.pkl`
  - `logistic_regression.pkl`
- Logistic regression input is standardized using data from `dataset/processed/train.csv`.
