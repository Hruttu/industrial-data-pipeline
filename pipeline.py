import numpy as np
import pandas as pd


def generate_industrial_data():
    """Simulates a raw, noisy L&T factory sensor stream with glitches."""
    np.random.seed(42)
    timestamps = pd.date_range(start="2026-01-01", periods=10, freq="min")
    base_temp = np.random.normal(loc=45, scale=2, size=10)

    # Injecting intentional factory sensor glitches
    base_temp[3] = 450.0  # Impossible high spike
    base_temp[7] = -99.0  # Impossible sensor drop

    df = pd.DataFrame({"Timestamp": timestamps, "Sensor_Temp_C": base_temp})
    return df


def clean_sensor_pipeline(raw_df):
    """Processes and sanitizes the noisy data stream using Pandas and NumPy."""
    cleaned_df = raw_df.copy()

    # Filter out extreme environmental anomalies/glitches
    lower_bound, upper_bound = 10.0, 100.0
    rolling_median = cleaned_df["Sensor_Temp_C"].rolling(window=3, min_periods=1).median()

    cleaned_df["Sensor_Temp_C"] = np.where(
        (cleaned_df["Sensor_Temp_C"] < lower_bound) | (cleaned_df["Sensor_Temp_C"] > upper_bound),
        rolling_median,
        cleaned_df["Sensor_Temp_C"],
    )
    return cleaned_df


if __name__ == "__main__":
    print("--- 1. RAW FACTORY DATA FROM L&T MACHINERY (WITH GLITCHES) ---")
    raw_data = generate_industrial_data()
    print(raw_data)

    print("\n--- 2. EXECUTING LTTS DATA CLEANING PIPELINE ---")
    clean_data = clean_sensor_pipeline(raw_data)
    print(clean_data)
    print("\nPipeline executed successfully. Data is ready for AI modeling.")