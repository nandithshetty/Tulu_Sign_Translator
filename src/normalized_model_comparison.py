
from pathlib import Path
from collections import Counter

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "processed" / "sign_landmarks.csv"
RESULT_FILE = ROOT / "processed" / "normalized_model_comparison.csv"
PREDICTION_FILE = ROOT / "processed" / "normalized_model_predictions.csv"

FEATURES = [f"f{i}" for i in range(126)]


def normalize_landmarks(values):
    output = values.copy()

    for start in (0, 63):
        hand = output[start:start + 63].reshape(21, 3)

        # All zeros represent a missing hand.
        if not (hand == 0).all():
            hand = hand - hand[0]
            scale = abs(hand).max()

            if scale > 0:
                hand = hand / scale

            output[start:start + 63] = hand.reshape(-1)

    return output


def majority_vote_results(test_df, predictions):
    frame_results = test_df[["video", "label"]].copy()
    frame_results["predicted"] = predictions
    rows = []

    for video, group in frame_results.groupby("video"):
        actual = group["label"].iloc[0]
        predicted = Counter(group["predicted"]).most_common(1)[0][0]

        rows.append({
            "video": video,
            "actual": actual,
            "predicted": predicted,
            "correct": actual == predicted,
        })

    return pd.DataFrame(rows)


def main():
    print("Loading landmark dataset...")
    df = pd.read_csv(DATA_FILE)

    missing = set(["label", "video"] + FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df.dropna(subset=["label", "video"] + FEATURES).copy()
    video_labels = df[["video", "label"]].drop_duplicates()

    if video_labels["video"].duplicated().any():
        raise ValueError("A video ID has multiple labels.")

    train_videos, test_videos = train_test_split(
        video_labels["video"],
        test_size=0.20,
        random_state=42,
        stratify=video_labels["label"],
    )

    train_df = df[df["video"].isin(train_videos)].copy()
    test_df = df[df["video"].isin(test_videos)].copy()

    print(f"Training videos: {len(train_videos)}")
    print(f"Testing videos : {len(test_videos)}")

    # Normalize each frame using the same method as the previous experiment.
    print("Normalizing landmarks...")
    X_train_norm = pd.DataFrame(
        [normalize_landmarks(row) for row in train_df[FEATURES].to_numpy()],
        columns=FEATURES,
        index=train_df.index,
    )
    X_test_norm = pd.DataFrame(
        [normalize_landmarks(row) for row in test_df[FEATURES].to_numpy()],
        columns=FEATURES,
        index=test_df.index,
    )

    y_train = train_df["label"]
    y_test = test_df["label"]

    models = {
        "Normalized Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        ),
        "Normalized Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        ),
    }

    summaries = []
    all_predictions = []

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_norm, y_train)
        frame_predictions = model.predict(X_test_norm)

        frame_accuracy = accuracy_score(y_test, frame_predictions)
        video_results = majority_vote_results(
            test_df, frame_predictions
        )
        video_accuracy = accuracy_score(
            video_results["actual"],
            video_results["predicted"],
        )

        print(f"Frame-level accuracy: {frame_accuracy * 100:.2f}%")
        print(f"Video-level accuracy: {video_accuracy * 100:.2f}%")
        print(
            f"Correct videos: {int(video_results['correct'].sum())}"
            f" / {len(video_results)}"
        )

        summaries.append({
            "Model": name,
            "Frame_Accuracy_Percent": round(frame_accuracy * 100, 2),
            "Video_Accuracy_Percent": round(video_accuracy * 100, 2),
            "Test_Videos": len(video_results),
            "Correct_Videos": int(video_results["correct"].sum()),
            "Incorrect_Videos": int((~video_results["correct"]).sum()),
        })

        video_results["model"] = name
        all_predictions.append(video_results)

    summary = pd.DataFrame(summaries).sort_values(
        "Video_Accuracy_Percent", ascending=False
    )
    summary.to_csv(RESULT_FILE, index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(
        PREDICTION_FILE, index=False
    )

    print("\n=== NORMALIZED MODEL COMPARISON ===")
    print(summary.to_string(index=False))
    print(f"\nSaved results: {RESULT_FILE}")
    print(f"Saved predictions: {PREDICTION_FILE}")
    print("\nYour existing sign_model.pkl was not changed.")


if __name__ == "__main__":
    main()