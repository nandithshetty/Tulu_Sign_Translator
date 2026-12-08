
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = ROOT / "processed" / "sign_landmarks.csv"
RESULT_FILE = ROOT / "processed" / "per_class_results.csv"

data = pd.read_csv(DATA_FILE)
results = pd.read_csv(RESULT_FILE)

# Count each video once, not once per frame.
videos = data[["video", "label"]].drop_duplicates()
video_counts = (
    videos.groupby("label")["video"]
    .nunique()
    .rename("total_videos")
)

# Get the recall for each sign from the evaluation report.
results = results.rename(columns={"class": "label"})
results["recall"] = pd.to_numeric(
    results["recall"], errors="coerce"
)

summary = results.merge(
    video_counts,
    left_on="label",
    right_index=True,
    how="left",
)

summary = summary[
    summary["label"].astype(str).str.match(r"^\d+\.")
].copy()

summary["recall_percent"] = summary["recall"] * 100

print("\n=== CLASSES WITH THE LOWEST RECALL ===")
print(
    summary.sort_values("recall")
    [["label", "total_videos", "recall_percent", "support"]]
    .head(15)
    .to_string(index=False, formatters={
        "recall_percent": "{:.2f}%".format
    })
)

print("\n=== CLASSES WITH THE MOST TRAINING VIDEOS ===")
print(
    video_counts.sort_values(ascending=False)
    .head(10)
    .to_string()
)

output = ROOT / "processed" / "class_diagnostics.csv"
summary.to_csv(output, index=False)

print(f"\nFull diagnostic saved to: {output}")