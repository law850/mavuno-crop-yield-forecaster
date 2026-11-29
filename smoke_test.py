
import joblib
import pandas as pd
import numpy as np
import sys

def run_smoke_test():
    print("Starting smoke test...")
    try:
        # 1. Load the model
        model_path = 'models/G03_model.joblib' 
        model = joblib.load(model_path)
        print("✅ Model loaded successfully.")
        
        # 2. Load the data to get 3 test rows
        data_path = 'data/clean_crops.csv'
        df = pd.read_csv(data_path)
        
        # Get 3 rows from the test years (2010+)
        test_rows = df[df['Year'] >= 2010].drop(columns=['yield_hg_ha', 'log_yield', 'Area']).head(3)
        
        # 3. Make predictions
        predictions = model.predict(test_rows)
        print(f"✅ Predictions successful: {predictions}")
        print("Smoke test passed!")
        
    except Exception as e:
        print(f"❌ Smoke test FAILED: {e}")
        sys.exit(1) # Stop with an error code

if __name__ == "__main__":
    run_smoke_test()
