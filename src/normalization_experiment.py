
from pathlib import Path
from collections import Counter

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "processed" / "sign_landmarks.csv"
RESULT_FILE = ROOT / "processed" / "normalization_experiment.csv"
PREDICTION_FILE = ROOT / "processed" / "normalization_predictions.csv"

N_FEATURES = 126


def normalize_landmarks(values):
    """
    Normalize each detected hand independently:
    - translate coordinates relative to its wrist
    - scale by the largest wrist-relative coordinate magnitude

    An all-zero hand stays all zero.
    """
    output = values.copy()

    for start in (0, 63):
        hand = output[start:start + 63].reshape(21, 3)

        # An all-zero block represents a missing hand.
        if not (hand == 0).all():
            hand = hand - hand[0]

            scale = abs(hand).max()
            if scale > 0:
                hand = hand / scale

            output[start:start + 63] = hand.reshape(-1)

    return output


def video_accuracy(test_df, predictions):
    results = []

    frame_df = test_df[["video", "label"]].copy()
    frame_df["prediction"] = predictions

    for video, group in frame_df.groupby("video"):
        actual = group["label"].iloc[0]
        predicted = Counter(group["prediction"]).most_common(1)[0][0]

        results.append({
            "video": video,
            "actual": actual,
            "predicted": predicted,
            "correct": actual == predicted,
        })

    result_df = pd.DataFrame(results)
    return accuracy_score(result_df["actual"], result_df["predicted"]), result_df


def main():
    print("Loading landmark dataset...")
    df = pd.read_csv(DATA_FILE)

    features = [f"f{i}" for i in range(N_FEATURES)]
    missing = set(["label", "video"] + features) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["label", "video"] + features).copy()
    video_labels = df[["video", "label"]].drop_duplicates()

    if video_labels["video"].duplicated().any():
        raise ValueError("A video ID has more than one label.")

    train_videos, test_videos = train_test_split(
        video_labels["video"],
        test_size=0.20,
        random_state=42,
        stratify=video_labels["label"],
    )

    train_df = df[df["video"].isin(train_videos)].copy()
    test_df = df[df["video"].isin(test_videos)].copy()

    raw_train = train_df[features].to_numpy()
    raw_test = test_df[features].to_numpy()

    normalized_train = pd.DataFrame(
        [normalize_landmarks(row) for row in raw_train],
        columns=features,
        index=train_df.index,
    )
    normalized_test = pd.DataFrame(
        [normalize_landmarks(row) for row in raw_test],
        columns=features,
        index=test_df.index,
    )

    y_train = train_df["label"]
    y_test = test_df["label"]

    experiments = [
        ("Raw coordinates", train_df[features], test_df[features]),
        ("Normalized coordinates", normalized_train, normalized_test),
    ]

    summaries = []
    prediction_outputs = []

    for name, x_train, x_test in experiments:
        print("\n" + "=" * 55)
        print(f"Training Extra Trees with {name}")
        print("=" * 55)

        model = ExtraTreesClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        )
        model.fit(x_train, y_train)
        frame_predictions = model.predict(x_test)

        frame_acc = accuracy_score(y_test, frame_predictions)
        video_acc, video_results = video_accuracy(
            test_df, frame_predictions
        )

        print(f"Frame-level accuracy: {frame_acc * 100:.2f}%")
        print(f"Video-level accuracy: {video_acc * 100:.2f}%")

        summaries.append({
            "Experiment": name,
            "Frame_Accuracy_Percent": round(frame_acc * 100, 2),
            "Video_Accuracy_Percent": round(video_acc * 100, 2),
            "Test_Videos": len(video_results),
            "Correct_Videos": int(video_results["correct"].sum()),
            "Incorrect_Videos": int((~video_results["correct"]).sum()),
        })

        video_results["experiment"] = name
        prediction_outputs.append(video_results)

        if name == "Normalized coordinates":
            print("\nNormalized model classification report:")
            print(classification_report(
                y_test,
                frame_predictions,
                zero_division=0,
            ))

    pd.DataFrame(summaries).to_csv(RESULT_FILE, index=False)
    pd.concat(prediction_outputs, ignore_index=True).to_csv(
        PREDICTION_FILE, index=False
    )

    print("\nEXPERIMENT RESULTS")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"\nSaved summary: {RESULT_FILE}")
    print(f"Saved predictions: {PREDICTION_FILE}")
    print("\nThe existing models/sign_model.pkl was not changed.")


if __name__ == "__main__":
    main()