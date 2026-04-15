# BMW Project Workflow Diagram

This document shows how training and deployment flow between `bmw_sales_analysis.ipynb` and `app.py`.

## End-to-End Workflow

```mermaid
flowchart TD
    A[Start] --> B[Run bmw_sales_analysis.ipynb]
    B --> C[Install & Import Libraries]
    C --> D[Download Dataset from KaggleHub]
    D --> E[Data Cleaning + Encoding + Scaling]
    E --> F[EDA + Scree Plot + Visual Analysis]
    F --> G[Train Multiple Models]
    G --> H{Target Type}
    H -->|Classification| I[Metrics: Accuracy Precision Recall F1 TN FP FN TP]
    H -->|Regression| J[Metrics: R2 MAE RMSE]
    I --> K[Select Best Model]
    J --> K[Select Best Model]
    K --> L[Save Artifacts: best_model.pkl + model_bundle.pkl]
    L --> M[Run Streamlit App: app.py]
    M --> N[User Inputs Features in Sidebar]
    N --> O[Preprocess Input using Saved Scaler]
    O --> P[Predict using Saved Best Model]
    P --> Q[Show Prediction + Live Charts]
    Q --> R[End]
```

## File Responsibilities

- `bmw_sales_analysis.ipynb`
  - Builds and evaluates ML models.
  - Detects classification or regression.
  - Saves deployment-ready artifacts (`model_bundle.pkl`).

- `app.py`
  - Loads saved model artifacts.
  - Accepts interactive user input.
  - Runs prediction.
  - Displays professional dynamic visualizations.

## Runtime Order

1. Run notebook and generate `model_bundle.pkl`.
2. Install dependencies from `requirements.txt`.
3. Run app with:
   - `streamlit run app.py`
