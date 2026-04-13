# ⚡ Electricity Consumption Forecaster

This is an end-to-end **Data Science** project that forecasts future monthly electricity consumption using an XGBoost model. It features a complete data pipeline ranging from data ingestion, feature engineering, and model training, to a fully interactive UI built with Streamlit and beautiful interactive visualizations with Plotly.

## 🚀 Application Workflow

The application operates through the following workflow:

1.  **Data Ingestion**: 
    - The application loads historical monthly electricity consumption data.
    - If no dataset is found, a synthetic but realistic dataset (`dataset_generator.py`) is generated simulating 10 years of monthly usage incorporating trends, seasonality, and noise.
2.  **Data Preprocessing & Feature Engineering**: 
    - Raw date values are parsed and converted into time-series features (Year, Month, Quarter) (`model_pipeline.py`).
    - Lag features (previous month's consumption) are created to give the model historical context.
3.  **Model Training & Evaluation**: 
    - The dataset is split into training and testing sets.
    - An **XGBoost Regressor** is trained on historical data.
    - Model performance is evaluated using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) on the test hold-out set.
4.  **Future Forecasting**: 
    - The trained model auto-regressively predicts future consumption for a user-specified horizon (3 to 24 months).
5.  **Interactive Visualizations**: 
    - Streamlit renders the UI, and Plotly is used to create dynamic, interactive charts for historical data, test-set performance, and future forecasts.

## 🛠️ Setup and Installation

### Prerequisites
- Python 3.8+
- pip

### 1. Clone the repository
```bash
git clone <YOUR-GITHUB-REPO-URL>
cd Electricity_Forecaster
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Application
Start the Streamlit server locally:
```bash
streamlit run app.py
```

## 🚀 Deployment

The recommended way to deploy this application is using **Streamlit Community Cloud**:
1. Push this repository to your GitHub account.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3. Click on **New App**.
4. Choose the repository, branch, and set the main file path to `app.py`.
5. Click **Deploy!**

## 📂 Project Structure
- `app.py`: Main Streamlit application file containing the UI and layout.
- `model_pipeline.py`: Functions for loading data, feature engineering, model training, and forecasting.
- `dataset_generator.py`: Script to generate a realistic synthetic dataset if one is missing.
- `requirements.txt`: Python package dependencies.
