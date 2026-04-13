import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from model_pipeline import load_data, feature_engineering, train_model, forecast_future
import os

st.set_page_config(page_title="Electricity Forecaster", page_icon="⚡", layout="wide")

# Custom CSS for UI styling
st.markdown("""
<style>
    .metric-card {
        background-color: #1E1E1E;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        text-align: center;
        color: white;
    }
    .metric-value {
        font-size: 28px;
        font-weight: bold;
        color: #4CAF50;
    }
    .stApp {
        background-color: #0E1117;
    }
    /* Adding micro-animations */
    .metric-card:hover {
        transform: translateY(-5px);
        transition: transform 0.3s ease;
        box-shadow: 0 6px 12px rgba(76, 175, 80, 0.2);
    }
</style>
""", unsafe_allow_html=True)

st.title("⚡ Monthly Electricity Consumption Forecasting")
st.markdown("Forecast future electricity usage using an XGBoost Machine Learning Model on historical consumption data.")

# Sidebar
st.sidebar.header("Settings")
forecast_horizon = st.sidebar.slider("Forecast Horizon (Months)", min_value=3, max_value=24, value=12)

# Ensure Data exists
data_file = "monthly_electricity_data.csv"
if not os.path.exists(data_file):
    with st.spinner("Generating Synthetic Data (Simulation of Kaggle Dataset)..."):
        import dataset_generator
        dataset_generator.generate_dataset(data_file)
    st.success("Dataset Ready!")

# Load and Process Data
with st.spinner("Loading and processing data..."):
    df = load_data(data_file)
    processed_df = feature_engineering(df)
    model, mae, rmse, results_df, full_data = train_model(processed_df)
    forecast_df = forecast_future(model, full_data.copy(), steps=forecast_horizon)

tab1, tab2, tab3 = st.tabs(["📊 Data Overview", "📈 Model Evaluation", "🔮 Future Forecast"])

with tab1:
    st.subheader("Historical Consumption")
    fig_hist = px.line(df, x="Date", y="Consumption_kWh", title="Monthly Electricity Consumption Over Time", 
                       line_shape='spline', markers=True)
    fig_hist.update_traces(line_color="#00BCD4")
    fig_hist.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
    st.plotly_chart(fig_hist, use_container_width=True)
    
    st.subheader("Dataset Preview")
    st.dataframe(df.tail(10), use_container_width=True)

with tab2:
    st.subheader("Model Performance (Test Set)")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h4>Mean Absolute Error (MAE)</h4>
            <div class="metric-value">{mae:.2f} kWh</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h4>Root Mean Squared Error (RMSE)</h4>
            <div class="metric-value">{rmse:.2f} kWh</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Actual vs Predicted on Test Set")
    
    fig_eval = go.Figure()
    fig_eval.add_trace(go.Scatter(x=results_df['Date'], y=results_df['Consumption_kWh'], mode='lines', name='Actual', line=dict(color='#FF9800')))
    fig_eval.add_trace(go.Scatter(x=results_df['Date'], y=results_df['Predicted'], mode='lines', name='Predicted', line=dict(color='#4CAF50', dash='dash')))
    fig_eval.update_layout(title="Test Data Predictions", xaxis_title="Date", yaxis_title="Consumption (kWh)", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
    st.plotly_chart(fig_eval, use_container_width=True)

with tab3:
    st.subheader(f"Next {forecast_horizon} Months Forecast")
    
    fig_fore = go.Figure()
    # Plot last 2 years of actual data for context
    context_df = df.tail(24)
    fig_fore.add_trace(go.Scatter(x=context_df['Date'], y=context_df['Consumption_kWh'], mode='lines', name='Historical', line=dict(color='#00BCD4')))
    
    # Plot forecast
    fig_fore.add_trace(go.Scatter(x=forecast_df['Date'], y=forecast_df['Forecasted_kWh'], mode='lines+markers', name='Forecast', line=dict(color='#E91E63', dash='dot')))
    
    fig_fore.update_layout(title="Future Electricity Usage Prediction", xaxis_title="Date", yaxis_title="Consumption (kWh)", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
    st.plotly_chart(fig_fore, use_container_width=True)
    
    st.subheader("Forecasted Values Dataframe")
    st.dataframe(forecast_df, use_container_width=True)
