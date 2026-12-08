
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "processed" / "sign_landmarks.csv"
MODEL_FILE = ROOT / "models" / "sign_model.pkl"
BACKUP_FILE = ROOT / "models" / "sign_model_backup.pkl"
COMPARISON_FILE = ROOT / "processed" / "model_comparison.csv"


def normalize_landmarks(values):
    """Normalize each hand relative to its wrist and scale it."""
    output = np.asarray(values, dtype=np.float32).copy()

    for start in (0, 63):
        hand = output[start:start + 63].reshape(21, 3)

        if not np.all(hand == 0):
            hand = hand - hand[0]
            scale = np.abs(hand).max()

            if scale > 0:
                hand = hand / scale

            output[start:start + 63] = hand.reshape(-1)

    return output


def main():
    print("=" * 60)
    print("TULU SIGN TRANSLATOR - NORMALIZED MODEL TRAINING")
    print("=" * 60)

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    if not BACKUP_FILE.exists():
        raise FileNotFoundError(
            "Model backup not found. Existing model was not changed."
        )

    df = pd.read_csv(DATA_FILE)

    features = [f"f{i}" for i in range(126)]
    required = ["label", "video"] + features
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df.dropna(subset=required).copy()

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

    print(f"Rows: {len(df)}")
    print(f"Classes: {df['label'].nunique()}")
    print(f"Training videos: {len(train_videos)}")
    print(f"Testing videos: {len(test_videos)}")
    print("Normalizing landmarks...")

    X_train = np.stack([
        normalize_landmarks(row)
        for row in train_df[features].to_numpy()
    ])
    X_test = np.stack([
        normalize_landmarks(row)
        for row in test_df[features].to_numpy()
    ])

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

    results = []
    best_model = None
    best_name = None
    best_accuracy = -1.0

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        print(f"Frame test accuracy: {accuracy * 100:.2f}%")

        results.append({
            "Model": name,
            "Accuracy_Percent": round(accuracy * 100, 2),
            "Training_Rows": len(train_df),
            "Testing_Rows": len(test_df),
            "Features": len(features),
            "Classes": df["label"].nunique(),
        })

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_name = name
            best_model = model

    comparison = pd.DataFrame(results).sort_values(
        "Accuracy_Percent", ascending=False
    )
    comparison.to_csv(COMPARISON_FILE, index=False)

    print("\nClassification report:")
    print(classification_report(
        y_test,
        best_model.predict(X_test),
        zero_division=0,
    ))

    # Save to a temporary file first; keep the original backup untouched.
    temp_file = MODEL_FILE.with_name("sign_model_normalized_temp.pkl")

    joblib.dump({
        "model": best_model,
        "feature_columns": features,
        "classes": sorted(df["label"].unique().tolist()),
        "model_name": best_name,
        "test_accuracy": best_accuracy,
        "normalized": True,
    }, temp_file)

    # Replace the active model only after training and saving succeed.
    temp_file.replace(MODEL_FILE)

    print("\nTRAINING COMPLETE")
    print(f"Best model: {best_name}")
    print(f"Frame test accuracy: {best_accuracy * 100:.2f}%")
    print(f"Classes: {df['label'].nunique()}")
    print(f"Saved: {MODEL_FILE}")
    print("Backup remains unchanged.")


if __name__ == "__main__":
    main()
