# Full MLOps Lifecycle Platform — Customer Churn Prediction

End-to-end MLOps pipeline: from synthetic data generation to a containerized,
production-ready REST API — covering data engineering, classical ML, deep learning,
experiment tracking, model export, serving, distributed scaling, and Docker deployment.

## Problem Statement
Binary classification — predict whether a customer will churn (leave) based on
account/usage attributes. Built with synthetic data (`sklearn.make_classification`),
designed to be swapped for a real dataset (e.g. Telco Churn) with minimal changes.

## Tech Stack
Python | Scikit-learn | XGBoost | LightGBM | PyTorch | MLflow | ONNX | ONNX Runtime |
FastAPI | Ray | Docker

## Architecture

```
Raw Data (synthetic)
  -> Preprocessing (scaling, train/test split)
  -> Model Training (Sklearn/XGBoost/LightGBM + PyTorch)
  -> Experiment Tracking (MLflow)
  -> Best Model Selection (PyTorch NN)
  -> ONNX Export (faster, portable inference)
  -> FastAPI Serving (REST API)
  -> Ray (distributed batch inference)
  -> Docker (containerized deployment)
```

## Project Structure
```
mlops-churn-platform/
├── data/
│   ├── raw/            # generated synthetic data
│   └── processed/      # scaled train/test splits
├── src/
│   ├── data_layer/      # data generation + preprocessing
│   ├── models/          # baseline, pytorch, onnx export
│   ├── training/        # mlflow tracking, ray scaling
│   └── serving/         # fastapi app
├── models/saved/         # trained models, scaler, onnx file
├── docs/                # phase-by-phase documentation
├── tests/                # end-to-end pipeline test
├── mlruns/               # mlflow experiment logs
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── run_pipeline.bat      # one-command full retraining pipeline
```

## Results Summary

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.858 | 0.794 | 0.593 | 0.679 | 0.885 |
| Random Forest | 0.939 | 0.903 | 0.850 | 0.876 | 0.967 |
| XGBoost | 0.938 | 0.884 | 0.870 | 0.877 | 0.973 |
| LightGBM | 0.938 | 0.896 | 0.854 | 0.875 | 0.975 |
| **PyTorch NN (best)** | 0.961 | 0.918 | 0.929 | **0.923** | 0.983 |

- ONNX export: 1.23x faster inference than native PyTorch, with negligible output difference (~1e-7).
- FastAPI `/predict` endpoint returns churn prediction + probability + risk level (Low/Medium/High).
- Ray distributed inference tested at scale (50,000 rows); found parallelization overhead exceeded benefit at this task size — a real, documented finding (see docs/PHASE_8.md).
- Fully containerized with Docker — API verified to behave identically inside the container as outside it.

## How to Run

### 1. Setup
```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the full training pipeline (data -> models -> tracking -> ONNX export)
```cmd
run_pipeline.bat
```

### 3. Serve the API
```cmd
uvicorn src.serving.app:app --reload
```
Visit `http://127.0.0.1:8000/docs` for interactive Swagger UI.

### 4. Run end-to-end tests
```cmd
python tests\test_pipeline.py
```

### 5. Build and run with Docker
```cmd
docker build -t churn-prediction-api .
docker run -d -p 8000:8000 --name churn-api churn-prediction-api
```

### 6. View MLflow experiment dashboard
```cmd
mlflow ui
```
Visit `http://127.0.0.1:5000`.

## Known Limitation
Model was trained on fully synthetic data (statistically generated, not rule-based),
so some predictions may not align with intuitive real-world business logic
(e.g., "more support calls -> higher churn risk"). This is expected — the project's
goal was to validate the full MLOps pipeline mechanics end-to-end. Swapping in a real
dataset (e.g., Telco Churn) would let the model learn genuine business patterns,
using the same pipeline unchanged.

## Documentation
Phase-by-phase build documentation, including all errors encountered and how they were
resolved, is available in `docs/PHASE_0.md` through `docs/PHASE_10.md`.
