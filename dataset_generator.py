import pandas as pd
import numpy as np

def generate_dataset(file_path="monthly_electricity_data.csv", years=10):
    np.random.seed(42)
    # Generate dates
    start_date = "2015-01-01"
    dates = pd.date_range(start=start_date, end="2025-12-31", freq='ME')
    
    # Base consumption pattern
    t = np.arange(len(dates))
    base_consumption = 5000 + 10 * t # Gradual linear trend
    
    # Seasonal effect (higher in Summer/Winter, lower in Spring/Autumn) - modeled via sine wave
    seasonality = 1500 * np.sin(2 * np.pi * t / 12) 
    
    # Random noise
    noise = np.random.normal(0, 300, len(dates))
    
    consumption = base_consumption + seasonality + noise
    
    df = pd.DataFrame({
        'Date': dates,
        'Consumption_kWh': consumption.astype(int)
    })
    
    df.to_csv(file_path, index=False)
    print(f"Dataset generated and saved to {file_path}")

if __name__ == "__main__":
    generate_dataset()
