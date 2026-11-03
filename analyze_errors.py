import pandas as pd
from pathlib import Path

# Location of the test predictions
csv_path = Path("results") / "test_predictions.csv"

if not csv_path.exists():
    raise FileNotFoundError(f"Prediction file not found: {csv_path}")

# Load the prediction results
df = pd.read_csv(csv_path)

print("=" * 60)
print("CNN CLASSIFICATION ERROR ANALYSIS")
print("=" * 60)

print("\nCSV columns:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head().to_string(index=False))

# Identify the columns containing actual and predicted labels.
# Update these names after checking the printed columns if necessary.
possible_true = ["true_label", "actual_label", "true", "actual", "y_true"]
possible_pred = ["predicted_label", "predicted", "prediction", "y_pred"]

true_col = next((c for c in possible_true if c in df.columns), None)
pred_col = next((c for c in possible_pred if c in df.columns), None)

if true_col is None or pred_col is None:
    print("\nCould not automatically identify the label columns.")
    print("Please share the column names and first five rows above.")
else:
    # Count incorrect actual-to-predicted class combinations
    errors = df[df[true_col] != df[pred_col]].copy()

    print(f"\nTotal test predictions: {len(df)}")
    print(f"Incorrect predictions: {len(errors)}")

    if errors.empty:
        print("No incorrect predictions found in the CSV.")
    else:
        counts = (
            errors.groupby([true_col, pred_col])
            .size()
            .reset_index(name="error_count")
            .sort_values("error_count", ascending=False)
        )

        print("\nTop 20 most common misclassifications:")
        print(counts.head(20).to_string(index=False))

        output_path = Path("results") / "top_misclassifications.csv"
        counts.to_csv(output_path, index=False)

        print(f"\nSaved results to: {output_path.resolve()}")