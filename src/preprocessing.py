
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

RAW_PATH = ROOT / "data" / "raw" / "dft-road-casualty-statistics-collision-2025.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "collision_processed.csv"

TARGET = "collision_severity"

# Features selected for the initial model
FEATURES = [
    "day_of_week",
    "time",
    "road_type",
    "speed_limit",
    "junction_detail",
    "light_conditions",
    "weather_conditions",
    "road_surface_conditions",
    "urban_or_rural_area",
    "number_of_vehicles",
    "number_of_casualties",
]

def preprocess_data():

    print("Loading collision dataset...")

    df = pd.read_csv(RAW_PATH, low_memory=False)

    # Check required columns
    required_columns = FEATURES + [TARGET]
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # Select required features and target
    df = df[required_columns].copy()

    # Remove records without target
    df = df.dropna(subset=[TARGET])

    # Convert target to integer
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)

    # Convert time to categorical text
    df["time"] = df["time"].fillna("Unknown").astype(str)

    # Handle missing values in remaining features
    categorical_columns = [
        "day_of_week",
        "road_type",
        "junction_detail",
        "light_conditions",
        "weather_conditions",
        "road_surface_conditions",
        "urban_or_rural_area",
    ]

    numeric_columns = [
        "speed_limit",
        "number_of_vehicles",
        "number_of_casualties",
    ]

    for col in categorical_columns:
        df[col] = df[col].fillna("Unknown").astype(str)

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    # Save processed dataset
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)

    print("\nPreprocessing completed!")
    print("Processed shape:", df.shape)
    print("\nTarget distribution:")
    print(df[TARGET].value_counts().sort_index())
    print("\nSaved to:", PROCESSED_PATH)


if __name__ == "__main__":
    preprocess_data()
