
import pandas as pd


def analyze_lab_results(results):
    """
    Compare laboratory results against supplied reference ranges.

    Expected input:
    [
        {
            "test": "Hemoglobin",
            "value": 13.5,
            "unit": "g/dL",
            "min": 12.0,
            "max": 16.0
        }
    ]
    """

    df = pd.DataFrame(results)

    required_columns = [
        "test", "value", "unit", "min", "max"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required field: {column}")

    if df.empty:
        raise ValueError("No laboratory results provided.")

    if df[required_columns].isnull().any().any():
        raise ValueError("Laboratory data contains missing values.")

    report = []

    for _, row in df.iterrows():

        value = float(row["value"])
        minimum = float(row["min"])
        maximum = float(row["max"])

        if minimum > maximum:
            raise ValueError(
                f"Invalid reference range for {row['test']}"
            )

        if minimum <= value <= maximum:
            status = "Normal"
        elif value < minimum:
            status = "Low"
        else:
            status = "High"

        report.append({
            "test": row["test"],
            "value": value,
            "unit": row["unit"],
            "reference_range": f"{minimum}-{maximum}",
            "status": status
        })

    return report


# Test the laboratory tool
if __name__ == "__main__":

    sample_results = [
        {
            "test": "Hemoglobin",
            "value": 13.5,
            "unit": "g/dL",
            "min": 12.0,
            "max": 16.0
        },
        {
            "test": "Glucose",
            "value": 150,
            "unit": "mg/dL",
            "min": 70,
            "max": 100
        },
        {
            "test": "Platelets",
            "value": 200,
            "unit": "10^3/uL",
            "min": 150,
            "max": 450
        }
    ]

    result = analyze_lab_results(sample_results)

    print("\n===== LABORATORY ANALYSIS =====")

    for item in result:
        print(item)
