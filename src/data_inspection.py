
from pathlib import Path
import pandas as pd

# Project root directory
ROOT = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = ROOT / "data" / "raw" / "dft-road-casualty-statistics-collision-2025.csv"

# Report output path
REPORT_PATH = ROOT / "reports" / "data_quality_report.txt"


def inspect_dataset():
    print("Loading collision dataset...")

    df = pd.read_csv(DATA_PATH, low_memory=False)

    report = []

    # 1. Dataset overview
    report.append("ROAD ACCIDENT DATASET INSPECTION")
    report.append("=" * 50)
    report.append(f"Number of rows: {df.shape[0]}")
    report.append(f"Number of columns: {df.shape[1]}")

    # 2. Column information
    report.append("\nCOLUMN INFORMATION")
    report.append("=" * 50)

    for column in df.columns:
        report.append(f"{column}: {df[column].dtype}")

    # 3. Missing values
    report.append("\nMISSING VALUES")
    report.append("=" * 50)

    missing = df.isnull().sum()
    report.append(missing[missing > 0].to_string())

    # 4. Duplicate records
    report.append("\nDUPLICATE RECORDS")
    report.append("=" * 50)
    report.append(f"Duplicate rows: {df.duplicated().sum()}")

    # 5. Target distribution
    report.append("\nCOLLISION SEVERITY DISTRIBUTION")
    report.append("=" * 50)

    severity_counts = df["collision_severity"].value_counts().sort_index()

    severity_labels = {
        1: "Fatal",
        2: "Serious",
        3: "Slight"
    }

    for code, count in severity_counts.items():
        label = severity_labels.get(code, "Unknown")
        percentage = (count / len(df)) * 100

        report.append(
            f"{label} ({code}): {count} records ({percentage:.2f}%)"
        )

    # 6. Save report
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

    print("\nDataset inspection completed!")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    inspect_dataset()
