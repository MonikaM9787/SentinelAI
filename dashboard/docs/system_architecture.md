
# SentinelAI – System Architecture

```mermaid
flowchart TD
    A[UNSW-NB15 Dataset] --> B[Data Preprocessing]
    B --> C[Feature Encoding]
    C --> D[Random Forest Model]
    C --> E[Isolation Forest Model]
    C --> F[Attack Type Classification]
    D --> G[Threat Detection]
    E --> G
    F --> G
    G --> H[SHAP Explainability]
    H --> I[Streamlit Dashboard]
    I --> J[Detection Summary]
    I --> K[Attack Visualization]
    I --> L[Download Results]
```
