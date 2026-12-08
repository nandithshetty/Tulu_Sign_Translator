from pathlib import Path
import cv2
import mediapipe as mp
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "processed"
OUTPUT_FILE = OUTPUT_DIR / "sign_landmarks.csv"

# Process all three categories
CATEGORIES = [
    "Greetings",
    "Home",
    "People"
]


# ============================================================
# MEDIAPIPE SETUP
# ============================================================

mp_hands = mp.solutions.hands


# ============================================================
# VIDEO EXTENSIONS
# ============================================================

VIDEO_EXTENSIONS = {
    ".mp4",
    ".MP4",
    ".mov",
    ".MOV",
    ".avi",
    ".AVI",
    ".mkv",
    ".MKV"
}


# ============================================================
# EXTRACT LANDMARKS FROM ONE VIDEO
# ============================================================

def extract_video_landmarks(video_path, label, video_id, hands):
    """
    Extract MediaPipe hand landmarks from every frame
    where at least one hand is detected.

    Each row contains:
        label
        video
        frame
        126 landmark features

    126 = 2 hands × 21 landmarks × 3 coordinates
    """

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open: {video_path}")
        return []

    rows = []
    frame_number = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        # Convert BGR → RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb_frame)

        # Skip frames where no hand is detected
        if not results.multi_hand_landmarks:
            continue

        # Start with zeros for two hands
        features = [0.0] * 126

        # ----------------------------------------------------
        # Store detected hands
        # ----------------------------------------------------

        detected_hands = []

        for hand_landmarks in results.multi_hand_landmarks:

            hand_data = []

            for landmark in hand_landmarks.landmark:
                hand_data.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])

            detected_hands.append(hand_data)

        # ----------------------------------------------------
        # Put first hand into first 63 positions
        # second hand into next 63 positions
        # ----------------------------------------------------

        if len(detected_hands) >= 1:
            features[0:63] = detected_hands[0]

        if len(detected_hands) >= 2:
            features[63:126] = detected_hands[1]

        # ----------------------------------------------------
        # Create row
        # ----------------------------------------------------

        row = {
            "label": label,
            "video": video_id,
            "frame": frame_number
        }

        # Add landmark features
        for i, value in enumerate(features):
            row[f"f{i}"] = value

        rows.append(row)

    cap.release()

    return rows


# ============================================================
# MAIN EXTRACTION
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []

    total_videos = 0
    processed_videos = 0
    failed_videos = 0

    print("=" * 70)
    print("TULU SIGN LANGUAGE TRANSLATOR")
    print("MediaPipe Landmark Extraction")
    print("=" * 70)

    print()
    print(f"Dataset folder: {DATASET_DIR}")
    print(f"Output file:    {OUTPUT_FILE}")
    print()

    # --------------------------------------------------------
    # Count videos first
    # --------------------------------------------------------

    print("Scanning dataset...")
    print()

    video_files = []

    for category in CATEGORIES:

        category_path = DATASET_DIR / category

        if not category_path.exists():
            print(f"WARNING: Category not found: {category_path}")
            continue

        for class_folder in sorted(category_path.iterdir()):

            if not class_folder.is_dir():
                continue

            for video_path in sorted(class_folder.iterdir()):

                if video_path.suffix in VIDEO_EXTENSIONS:
                    video_files.append(
                        (
                            category,
                            class_folder.name,
                            video_path
                        )
                    )

    total_videos = len(video_files)

    print(f"Categories found : {CATEGORIES}")
    print(f"Total videos     : {total_videos}")
    print()

    # --------------------------------------------------------
    # MediaPipe
    # --------------------------------------------------------

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        # ----------------------------------------------------
        # Process every video
        # ----------------------------------------------------

        for index, (category, class_name, video_path) in enumerate(
            video_files,
            start=1
        ):

            print(
                f"[{index}/{total_videos}] "
                f"{category} | "
                f"{class_name} | "
                f"{video_path.name}"
            )

            # ------------------------------------------------
            # IMPORTANT:
            # Include category + class in video ID.
            # This prevents duplicate video names from
            # different folders causing train/test leakage.
            # ------------------------------------------------

            video_id = (
                f"{category}/"
                f"{class_name}/"
                f"{video_path.stem}"
            )

            try:

                rows = extract_video_landmarks(
                    video_path=video_path,
                    label=class_name,
                    video_id=video_id,
                    hands=hands
                )

                if rows:

                    all_rows.extend(rows)
                    processed_videos += 1

                    print(
                        f"       Frames extracted: {len(rows)}"
                    )

                else:

                    failed_videos += 1

                    print(
                        "       No hand landmarks detected."
                    )

            except Exception as e:

                failed_videos += 1

                print(
                    f"       ERROR: {e}"
                )

    # ========================================================
    # SAVE CSV
    # ========================================================

    print()
    print("=" * 70)
    print("Saving landmark dataset...")
    print("=" * 70)

    if not all_rows:

        print()
        print("ERROR: No landmarks were extracted.")
        print("The CSV was not created.")
        return

    df = pd.DataFrame(all_rows)

    # Make sure columns are in the correct order
    feature_columns = [
        f"f{i}" for i in range(126)
    ]

    columns = [
        "label",
        "video",
        "frame"
    ] + feature_columns

    df = df[columns]

    # Save / overwrite the previous CSV
    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print("EXTRACTION COMPLETE")
    print("=" * 70)

    print()
    print(f"Total videos found       : {total_videos}")
    print(f"Videos processed         : {processed_videos}")
    print(f"Videos with no landmarks : {failed_videos}")

    print()
    print(f"Total landmark rows      : {len(df)}")
    print(f"Total columns            : {len(df.columns)}")
    print(f"Total classes            : {df['label'].nunique()}")
    print(f"Output file              : {OUTPUT_FILE}")

    print()
    print("Classes:")
    print()

    class_counts = (
        df.groupby("label")["video"]
        .nunique()
        .sort_index()
    )

    for label, count in class_counts.items():
        print(f"  {label:<30} {count} videos")

    print()
    print("=" * 70)
    print("DONE")
    print("=" * 70)


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()