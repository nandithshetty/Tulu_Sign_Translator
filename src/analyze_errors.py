
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT / "processed" / "video_predictions.csv"

df = pd.read_csv(INPUT_FILE)

print("\n=== OVERALL RESULTS ===")
print(f"Total videos: {len(df)}")
print(f"Correct: {df['correct'].sum()}")
print(f"Incorrect: {(~df['correct']).sum()}")
print(f"Accuracy: {df['correct'].mean() * 100:.2f}%")

print("\n=== MOST COMMON CONFUSIONS ===")
errors = df[df["correct"] == False].copy()

if errors.empty:
    print("No incorrect predictions found.")
else:
    confusion = (
        errors.groupby(["actual", "predicted"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    print(confusion.head(20).to_string(index=False))

    output_file = ROOT / "processed" / "error_analysis.csv"
    confusion.to_csv(output_file, index=False)
    print(f"\nSaved confusion summary to: {output_file}")

print("\n=== PER-CLASS VIDEO RESULTS ===")
report = classification_report(
    df["actual"],
    df["predicted"],
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(report).T
report_df.index.name = "class"
report_file = ROOT / "processed" / "per_class_results.csv"
report_df.to_csv(report_file)

print(f"Saved per-class results to: {report_file}")
print("\nAnalysis complete.")