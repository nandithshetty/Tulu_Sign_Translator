
from pathlib import Path
from collections import Counter

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = ROOT / "processed" / "sign_landmarks.csv"
MODEL_FILE = ROOT / "models" / "sign_model.pkl"


def main():
    print("Loading dataset and trained model...")

    df = pd.read_csv(DATA_FILE)
    saved = joblib.load(MODEL_FILE)

    # The corrected training script saves the model in a dictionary.
    model = saved["model"]
    features = saved["feature_columns"]

    # Re-create the same video-level test split used during training.
    videos = df[["video", "label"]].drop_duplicates()

    from sklearn.model_selection import train_test_split

    train_videos, test_videos = train_test_split(
        videos["video"],
        test_size=0.20,
        random_state=42,
        stratify=videos["label"],
    )

    test_df = df[df["video"].isin(test_videos)].copy()

    print("Predicting test frames...")
    test_df["prediction"] = model.predict(test_df[features])

    frame_accuracy = accuracy_score(
        test_df["label"],
        test_df["prediction"],
    )

    # Aggregate frame predictions into one prediction per video.
    video_results = []

    for video, group in test_df.groupby("video"):
        true_label = group["label"].iloc[0]
        predicted_label = Counter(
            group["prediction"]
        ).most_common(1)[0][0]

        video_results.append({
            "video": video,
            "actual": true_label,
            "predicted": predicted_label,
            "correct": true_label == predicted_label,
        })

    results = pd.DataFrame(video_results)
    video_accuracy = accuracy_score(
        results["actual"],
        results["predicted"],
    )

    output_file = ROOT / "processed" / "video_predictions.csv"
    results.to_csv(output_file, index=False)

    print("\n" + "=" * 50)
    print("VIDEO-LEVEL EVALUATION")
    print("=" * 50)
    print(f"Test videos          : {len(results)}")
    print(f"Frame-level accuracy : {frame_accuracy * 100:.2f}%")
    print(f"Video-level accuracy : {video_accuracy * 100:.2f}%")
    print(f"Correct videos       : {results['correct'].sum()}")
    print(f"Incorrect videos     : {(~results['correct']).sum()}")
    print(f"Saved predictions    : {output_file}")
    print("=" * 50)


if __name__ == "__main__":
    main()