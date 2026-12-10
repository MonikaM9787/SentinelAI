

import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="SentinelAI",
    page_icon="🛡️",
    layout="wide"
)

# ---------------------------------
# 2. LOAD SAVED MODELS
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

model = joblib.load(
    MODEL_DIR / "random_forest_model.pkl"
)

imputer = joblib.load(
    MODEL_DIR / "imputer.pkl"
)

features = joblib.load(
    MODEL_DIR / "features.pkl"
)

iso_model = joblib.load(
    MODEL_DIR / "isolation_forest_model.pkl"
)

# Load Attack Type Classification Model
attack_type_model = joblib.load(
    MODEL_DIR / "attack_type_model.pkl"
)

# ---------------------------------
# 3. DASHBOARD TITLE
# ---------------------------------

st.title("🛡️ SentinelAI")

st.subheader(
    "AI-Based Cyber Threat Detection System"
)

st.write(
    "Upload network traffic CSV to identify "
    "normal and malicious network activity."
)

st.divider()

# ---------------------------------
# 4. UPLOAD DATASET
# ---------------------------------

uploaded_file = st.file_uploader(
    "Upload Network Traffic CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        data = pd.read_csv(uploaded_file)

        st.success("Dataset uploaded successfully!")

        # ---------------------------------
        # 5. DATASET PREVIEW
        # ---------------------------------

        st.write("### Dataset Preview")

        st.dataframe(data.head())

        # ---------------------------------
        # 6. DATA PREPROCESSING
        # ---------------------------------

        X = data.drop(
            columns=["label", "attack_cat", "id"],
            errors="ignore"
        )

        X = pd.get_dummies(X)

        X = X.reindex(
            columns=features,
            fill_value=0
        )

        X = pd.DataFrame(
            imputer.transform(X),
            columns=features
        )

        # ---------------------------------
        # 7. RANDOM FOREST PREDICTION
        # ---------------------------------

        predictions = model.predict(X)

        # ---------------------------------
        # 8. ISOLATION FOREST DETECTION
        # ---------------------------------

        anomaly_predictions = iso_model.predict(X)

        # ---------------------------------
        # 9. ATTACK TYPE CLASSIFICATION
        # ---------------------------------

        attack_types = attack_type_model.predict(X)

        # ---------------------------------
        # 10. PREPARE RESULTS
        # ---------------------------------

        results = data.copy()

        results["Prediction"] = [
            "Attack" if p == 1 else "Normal"
            for p in predictions
        ]

        results["Anomaly Status"] = [
            "Anomaly" if p == -1 else "Normal"
            for p in anomaly_predictions
        ]

        results["Attack Type"] = [
            (
                str(attack_type)
                if str(attack_type).strip().lower() != "normal"
                else "Attack - Type Uncertain"
            )
            if prediction == 1
            else "Normal"
            for prediction, attack_type in zip(
                predictions, attack_types
            )
        ]

        # ---------------------------------
        # 11. MODEL PERFORMANCE
        # ---------------------------------

        if "label" in data.columns:

            actual = data["label"]

            accuracy = accuracy_score(
                actual,
                predictions
            )

            st.write("### Model Performance")

            st.metric(
                "Random Forest Accuracy",
                f"{accuracy * 100:.2f}%"
            )

            st.text(
                classification_report(
                    actual,
                    predictions,
                    labels=[0, 1],
                    target_names=["Normal", "Attack"],
                    zero_division=0
                )
            )

            # Confusion Matrix

            st.write("### Confusion Matrix")

            cm = confusion_matrix(
                actual,
                predictions,
                labels=[0, 1]
            )

            cm_df = pd.DataFrame(
                cm,
                index=["Actual Normal", "Actual Attack"],
                columns=[
                    "Predicted Normal",
                    "Predicted Attack"
                ]
            )

            st.dataframe(cm_df)

        # ---------------------------------
        # 12. DETECTION SUMMARY
        # ---------------------------------

        total = len(predictions)

        attacks = int(
            (predictions == 1).sum()
        )

        normal = total - attacks

        anomaly_count = int(
            (anomaly_predictions == -1).sum()
        )

        st.write("### Detection Summary")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Records", total)

        col2.metric("Normal Traffic", normal)

        col3.metric("Attack Traffic", attacks)

        col4.metric("Anomalies", anomaly_count)

        # ---------------------------------
        # 13. ATTACK TYPE ANALYSIS
        # ---------------------------------

        st.write("### Attack Type Analysis")

        attack_counts = results[
            results["Prediction"] == "Attack"
        ]["Attack Type"].value_counts()

        if not attack_counts.empty:

            st.bar_chart(attack_counts,  horizontal=True)
            

            st.write("Attack Type Distribution")

            st.dataframe(
                attack_counts.rename("Records")
            )

        else:

            st.info("No attacks detected in this dataset.")

        # ---------------------------------
        # 14. PREDICTION RESULTS
        # ---------------------------------

        st.write("### Prediction Results")

        st.dataframe(
            results,
            use_container_width=True
        )

        # ---------------------------------
        # 15. SHAP EXPLAINABLE AI
        # ---------------------------------

        st.write("### SHAP - Explainable AI")

        st.write(
            "SHAP explains which network features "
            "influence the Random Forest predictions."
        )

        try:

            X_sample = X.sample(
                min(50, len(X)),
                random_state=42
            )

            explainer = shap.TreeExplainer(model)

            shap_values = explainer(X_sample)

            st.write("### Important Features")

            if len(shap_values.values.shape) == 3:

                shap.plots.bar(
                    shap_values[:, :, 1],
                    show=False
                )

            else:

                shap.plots.bar(
                    shap_values,
                    show=False
                )

            fig = plt.gcf()

            st.pyplot(fig)

            plt.close(fig)

            st.success(
                "SHAP explanation generated successfully!"
            )

        except Exception as e:

            st.warning(
                f"SHAP explanation error: {e}"
            )

        # ---------------------------------
        # 16. DOWNLOAD RESULTS
        # ---------------------------------

        st.write("### Download Results")

        st.download_button(
            label="Download Prediction Results",
            data=results.to_csv(index=False),
            file_name="sentinelai_results.csv",
            mime="text/csv"
        )

        st.success(
            "SentinelAI analysis completed successfully!"
        )

    except Exception as e:

        st.error(f"Error during analysis: {e}")
