from model_pipeline import load_data, feature_engineering, train_model
import pickle
import os
import dataset_generator

data_file = "monthly_electricity_data.csv"
if not os.path.exists(data_file):
    dataset_generator.generate_dataset(data_file)

df = load_data(data_file)
processed_df = feature_engineering(df)
model, mae, rmse, results_df, full_data = train_model(processed_df)

with open("xgboost_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Pickle generated successfully!")
