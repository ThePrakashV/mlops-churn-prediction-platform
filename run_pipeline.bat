@echo off
echo ============================================
echo Full MLOps Pipeline - Customer Churn Project
echo ============================================

echo.
echo [Step 1/6] Generating synthetic data...
python src\data_layer\generate_data.py
if errorlevel 1 goto :error

echo.
echo [Step 2/6] Preprocessing data...
python src\data_layer\preprocess.py
if errorlevel 1 goto :error

echo.
echo [Step 3/6] Training baseline models (Sklearn, XGBoost, LightGBM)...
python src\models\train_baseline.py
if errorlevel 1 goto :error

echo.
echo [Step 4/6] Training PyTorch neural network...
python src\models\train_pytorch.py
if errorlevel 1 goto :error

echo.
echo [Step 5/6] Tracking all experiments with MLflow...
python src\training\track_experiments.py
if errorlevel 1 goto :error

echo.
echo [Step 6/6] Exporting best model to ONNX...
python src\models\export_onnx.py
if errorlevel 1 goto :error

echo.
echo ============================================
echo PIPELINE COMPLETE - All steps ran successfully!
echo ============================================
echo Next steps:
echo   1. Run: uvicorn src.serving.app:app --reload    (to serve locally)
echo   2. Run: docker build -t churn-prediction-api .   (to containerize)
goto :end

:error
echo.
echo ============================================
echo PIPELINE FAILED at the step above. Check the error message.
echo ============================================

:end
pause