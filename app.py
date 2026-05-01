# app.py
import streamlit as st
import pandas as pd
import automl_pipeline as ap
import generate_tabular_data as gen
import joblib
import os

st.set_page_config(page_title="AutoML Experiment Runner", layout="centered")
st.title("AutoML Experiment Runner")

st.sidebar.header("Data")
if st.sidebar.button("Generate sample_tabular.csv (2000 rows)"):
    df = gen.generate_churn_like(2000)
    df.to_csv("sample_tabular.csv", index=False)
    st.sidebar.success("sample_tabular.csv generated")

uploaded = st.file_uploader("Or upload CSV (must contain target column 'churn')", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded)
    df.to_csv("sample_tabular.csv", index=False)
    st.success("Uploaded and saved sample_tabular.csv")

if os.path.exists("sample_tabular.csv"):
    df = pd.read_csv("sample_tabular.csv")
    st.write("Sample of data:")
    st.dataframe(df.head(10))
else:
    st.info("No data found. Generate or upload a CSV.")

st.sidebar.header("Run")
models = st.sidebar.multiselect("Models to run", ["logistic","random_forest","xgboost","lightgbm"], default=["logistic","random_forest","lightgbm"])
test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2)
run = st.sidebar.button("Run AutoML")

if run:
    if not os.path.exists("sample_tabular.csv"):
        st.error("No data file. Generate or upload first.")
    else:
        df = pd.read_csv("sample_tabular.csv")
        with st.spinner("Training models..."):
            summary, results, best_name, best_model = ap.run_models(df, test_size=test_size, models=models)
        st.success(f"Completed. Best model by ROC AUC: {best_name}")
        metrics_df = pd.DataFrame({k: v["metrics"] for k,v in results.items()}).T
        st.subheader("Model comparison")
        st.dataframe(metrics_df.style.format("{:.3f}"))
        st.write("Download metrics CSV:")
        metrics_df.to_csv("model_metrics.csv")
        st.markdown(f"- metrics saved to model_metrics.csv")
        st.subheader("Save best model")
        if st.button("Save best model to best_model.joblib"):
            ap.save_model(best_model, "best_model.joblib")
            st.success("Saved best_model.joblib")
        st.subheader("Inspect top model predictions sample")
        X = df.drop(columns=["churn","customer_id"], errors="ignore")
        preds = best_model.predict(X)
        probs = best_model.predict_proba(X)[:,1] if hasattr(best_model, "predict_proba") else best_model.decision_function(X)
        out = df.head(50).copy()
        out["pred"] = preds[:50]
        out["prob"] = probs[:50]
        st.dataframe(out)
        st.write("You can download the saved model file and metrics for your repo upload.")
