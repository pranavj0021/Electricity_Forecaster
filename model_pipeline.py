import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

def load_data(file_path="monthly_electricity_data.csv"):
    df = pd.read_csv(file_path, parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    return df

def feature_engineering(df):
    data = df.copy()
    data['Year'] = data['Date'].dt.year
    data['Month'] = data['Date'].dt.month
    
    # Lag features
    data['Lag_1'] = data['Consumption_kWh'].shift(1)
    data['Lag_2'] = data['Consumption_kWh'].shift(2)
    data['Lag_12'] = data['Consumption_kWh'].shift(12) # Yearly seasonality
    
    data = data.dropna().reset_index(drop=True)
    return data

def train_model(data):
    features = ['Year', 'Month', 'Lag_1', 'Lag_2', 'Lag_12']
    target = 'Consumption_kWh'
    
    # Train/Test split chronologically (last 20% for testing)
    train_size = int(len(data) * 0.8)
    train, test = data.iloc[:train_size], data.iloc[train_size:]
    
    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]
    
    # Initialize and train XGBoost Model
    model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    
    # Predictions
    preds = model.predict(X_test)
    
    # Metrics
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    
    # Prepare results dataframe for plotting
    results_df = test.copy()
    results_df['Predicted'] = preds
    
    return model, mae, rmse, results_df, data

def forecast_future(model, data, steps=12):
    features = ['Year', 'Month', 'Lag_1', 'Lag_2', 'Lag_12']
    future_data = data.tail(12).copy()
    forecasts = []
    
    last_date = data['Date'].max()
    
    for i in range(steps):
        next_date = last_date + pd.DateOffset(months=i+1)
        
        # We need the most recent lags
        lag_1 = data.iloc[-1]['Consumption_kWh'] if i == 0 else forecasts[-1]
        lag_2 = data.iloc[-2]['Consumption_kWh'] if i == 0 else (data.iloc[-1]['Consumption_kWh'] if i == 1 else forecasts[-2])
        # Lag 12 is precisely the value from 12 steps ago
        # Since we use data up to current point, if i < 12, it's from the original data
        lag_12 = data.iloc[-12+i]['Consumption_kWh'] if i < 12 else forecasts[i-12]
        
        row = pd.DataFrame([{
            'Year': next_date.year,
            'Month': next_date.month,
            'Lag_1': lag_1,
            'Lag_2': lag_2,
            'Lag_12': lag_12
        }])
        
        pred = model.predict(row[features])[0]
        forecasts.append(pred)
        
        # Append the new prediction to the end of data to be used in next iteration for lags
        # Not perfect simulation but a quick hack to advance the dataset
        new_row_for_lags = pd.DataFrame([{'Date': next_date, 'Consumption_kWh': pred, 'Year': next_date.year, 'Month': next_date.month}])
        data = pd.concat([data, new_row_for_lags], ignore_index=True)

    future_dates = [last_date + pd.DateOffset(months=i+1) for i in range(steps)]
    forecast_df = pd.DataFrame({'Date': future_dates, 'Forecasted_kWh': forecasts})
    return forecast_df
