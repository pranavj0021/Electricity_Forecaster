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
    .stApp {
        background-color: #0E1117;
    }
    .main-title {
        text-align: center;
        color: #4CAF50;
        padding-bottom: 20px;
    }
    /* Hide the Streamlit Deploy Button */
    .stDeployButton {
        display: none;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-title'>⚡ Electricity Consumption Forecaster</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 18px; color: lightgray;'>Predict future electricity consumption based on historical data patterns.</p><hr>", unsafe_allow_html=True)

# Sidebar settings for input
st.sidebar.header("🔮 Forecast Settings")
forecast_horizon = st.sidebar.slider("Forecast Horizon (Months)", min_value=3, max_value=24, value=12)
st.sidebar.markdown("---")
generate_btn = st.sidebar.button("Generate Forecast", type="primary", use_container_width=True)

if generate_btn:
    data_file = "monthly_electricity_data.csv"
    if not os.path.exists(data_file):
        with st.spinner("Initializing dataset..."):
            import dataset_generator
            dataset_generator.generate_dataset(data_file)
            
    with st.spinner("Analyzing data and predicting future trends..."):
        import pickle
        df = load_data(data_file)
        processed_df = feature_engineering(df)
        
        model_path = "xgboost_model.pkl"
        if os.path.exists(model_path):
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            full_data = processed_df
        else:
            model, mae, rmse, results_df, full_data = train_model(processed_df)
            with open(model_path, "wb") as f:
                pickle.dump(model, f)
                
        forecast_df = forecast_future(model, full_data.copy(), steps=forecast_horizon)
        
        st.success(f"Forecast successfully generated for the next {forecast_horizon} months!")
        
        st.subheader("📈 Electricity Usage Forecast")
        fig_fore = go.Figure()
        # Plot last 2 years of actual data for context
        context_df = df.tail(24)
        fig_fore.add_trace(go.Scatter(x=context_df['Date'], y=context_df['Consumption_kWh'], mode='lines', name='Historical Data', line=dict(color='#00BCD4', width=2)))
        
        # Plot forecast
        fig_fore.add_trace(go.Scatter(x=forecast_df['Date'], y=forecast_df['Forecasted_kWh'], mode='lines+markers', name='Predicted Forecast', line=dict(color='#E91E63', dash='dot', width=2)))
        
        fig_fore.update_layout(
            xaxis_title="Date", 
            yaxis_title="Consumption (kWh)", 
            plot_bgcolor="rgba(0,0,0,0)", 
            paper_bgcolor="rgba(0,0,0,0)", 
            font_color="white",
            hovermode="x unified",
            margin=dict(l=0, r=0, t=30, b=0)
        )
        st.plotly_chart(fig_fore, use_container_width=True)
        
        st.subheader("📄 Forecasted Values")
        st.dataframe(forecast_df, use_container_width=True)
else:
    st.info("👈 Please set your desired Forecast Horizon in the sidebar and click **'Generate Forecast'** to view the results.")
