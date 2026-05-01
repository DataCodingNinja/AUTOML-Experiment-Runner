# AutoML Experiment Runner (single-folder)

What: Lightweight AutoML runner for tabular classification. Runs multiple models (Logistic, RandomForest, XGBoost, LightGBM), compares metrics (ROC AUC, accuracy, F1), and saves the best model.

Why: Demonstrates model selection, preprocessing pipelines, evaluation, and model export — valuable for ML engineering and data scientist roles.

Files:
- requirements.txt
- generate_sample_tabular.py — creates sample_tabular.csv (synthetic churn-like data)
- sample_tabular.csv — generated after running generator or uploading your own
- automl_pipeline.py — core pipeline to train and evaluate models
- app.py — Streamlit UI: generate/upload data, run AutoML, save model & metrics
- model_metrics.csv — generated after run
- best_model.joblib — saved if you choose to save

Quick start:
1. Create venv and install:
   python -m venv venv
   source venv/bin/activate  # or venv\\Scripts\\activate on Windows
   pip install -r requirements.txt

2. Generate data:
   python generate_sample_tabular.py

   or use Streamlit app button.

3. Run Streamlit:
   streamlit run app.py

Resume bullets:
- Built an AutoML experiment runner comparing Logistic Regression, Random Forest, XGBoost and LightGBM; implemented preprocessing pipelines, model comparison, and model export.
- Included a Streamlit UI for data upload, training, metrics inspection, and saving the best model.

Notes:
- All files kept in one folder for easy GitHub upload.
- Adjust models and hyperparameters inside automl_pipeline.py for more thorough experiments.
