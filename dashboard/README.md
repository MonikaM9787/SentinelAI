# SentinelAI – AI-Based Network Intrusion Detection System

## Project Overview
SentinelAI is a machine learning-based Network Intrusion Detection System (NIDS) designed to identify normal network traffic and malicious activities using the UNSW-NB15 dataset.

It uses machine learning models to detect attacks, classify attack categories, and visualize network traffic through an interactive Streamlit dashboard.

## Features
- Normal and attack traffic detection
- Attack category classification
- Anomaly detection using Isolation Forest
- Random Forest-based classification
- SHAP-based feature importance and explainability
- Interactive Streamlit dashboard
- Confusion Matrix, ROC Curve and Precision-Recall Curve
- Downloadable prediction results

## Technologies Used
- Python
- Machine Learning
- Scikit-learn
- Pandas and NumPy
- Streamlit
- Matplotlib
- SHAP
- Joblib

## Dataset
UNSW-NB15 dataset:
- Training dataset: UNSW_NB15_training-set.csv
- Testing dataset: UNSW_NB15_testing-set.csv

## Model Performance
- Random Forest Accuracy: 87.19%
- Attack Recall: 99%
- Normal Recall: 73%

*Performance measured on the UNSW-NB15 testing dataset.*

## Project Structure
```text
SentinelAI/
├── dataset/
├── models/
├── notebooks/
├── results/
├── dashboard/
├── docs/
├── app.py
└── README.md
```

## How to Run

1. Clone or download the project.
2. Install the required dependencies:
   `pip install pandas numpy scikit-learn streamlit matplotlib shap joblib`
3. Run the application:
   `streamlit run app.py`
4. Upload a compatible network traffic CSV file.
5. View the detection results on the dashboard.

## Future Enhancements
- Improve false-positive detection.
- Real-time network traffic monitoring.
- Automated threat alerts.
- Deploy the application online.

## Project Status
Prototype – Under Development.