import cv2
import mediapipe as mp
import numpy as np
import joblib
import pandas as pd
from pathlib import Path
from collections import deque, Counter


# ============================================================
# 1. FILE PATHS
# ============================================================

MODEL_FILE = Path("models/sign_model.pkl")
MAPPING_FILE = Path("tulu_mapping.csv")


# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

print("Loading trained model...")

model_data = joblib.load(MODEL_FILE)

model = model_data["model"]
classes = model_data["classes"]

print("Model loaded successfully!")

print("\nClasses:")

for class_name in classes:
    print(f"  - {class_name}")


# ============================================================
# 3. LOAD TULU MAPPING
# ============================================================

print("\nLoading Tulu mapping...")

mapping_df = pd.read_csv(MAPPING_FILE)
mapping_df["tulu"] = mapping_df["tulu"].fillna("")

tulu_mapping = dict(
    zip(
        mapping_df["sign_label"],
        mapping_df["tulu"]
    )
)

print("Tulu mapping loaded successfully!")


# ============================================================
# 4. MEDIAPIPE HANDS
# ============================================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ============================================================
# 5. PREDICTION SMOOTHING SETTINGS
# ============================================================

# Store predictions from recent frames
prediction_history = deque(maxlen=7)

# Minimum confidence required
CONFIDENCE_THRESHOLD = 55.0

# Number of recent frames that must agree
MIN_STABLE_COUNT = 4


# ============================================================
# 6. START WEBCAM
# ============================================================

print("\nStarting webcam...")
print("Press Q to quit.")

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Could not open webcam.")

    exit()


# ============================================================
# 7. REAL-TIME PREDICTION
# ============================================================

while True:

    success, frame = cap.read()

    if not success:

        print("Could not read webcam frame.")

        break


    # --------------------------------------------------------
    # Mirror image
    # --------------------------------------------------------

    frame = cv2.flip(frame, 1)


    # --------------------------------------------------------
    # Convert BGR → RGB
    # --------------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # --------------------------------------------------------
    # Detect hands
    # --------------------------------------------------------

    result = hands.process(rgb_frame)


    landmarks = []


    # ========================================================
    # 8. EXTRACT LANDMARKS
    # ========================================================

    if result.multi_hand_landmarks:

        detected_hands = result.multi_hand_landmarks[:2]

        for hand_landmarks in detected_hands:

            for landmark in hand_landmarks.landmark:

                landmarks.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])


            # Draw hand landmarks

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )


    # ========================================================
    # 9. PAD LANDMARKS
    # ========================================================

    while len(landmarks) < 126:

        landmarks.append(0.0)


    landmarks = landmarks[:126]


    # ========================================================
    # 10. PREDICT SIGN
    # ========================================================

    if result.multi_hand_landmarks:

        input_data = np.array(
            landmarks
        ).reshape(1, -1)


        # ----------------------------------------------------
        # Raw prediction
        # ----------------------------------------------------

        raw_prediction = model.predict(
            input_data
        )[0]


        # ----------------------------------------------------
        # Confidence
        # ----------------------------------------------------

        try:

            probabilities = model.predict_proba(
                input_data
            )[0]

            confidence = (
                np.max(probabilities) * 100
            )

        except Exception:

            confidence = 0.0


        # ====================================================
        # 11. CONFIDENCE FILTER
        # ====================================================

        if confidence >= CONFIDENCE_THRESHOLD:

            prediction_history.append(
                raw_prediction
            )

        else:

            # Ignore low-confidence predictions
            prediction_history.append(
                "Uncertain"
            )


        # ====================================================
        # 12. MAJORITY VOTE
        # ====================================================

        stable_prediction = "Stabilizing..."

        stable_count = 0


        # Remove uncertain predictions
        valid_predictions = [
            p for p in prediction_history
            if p != "Uncertain"
        ]


        if len(valid_predictions) >= 4:

            counter = Counter(
                valid_predictions
            )

            stable_prediction, stable_count = (
                counter.most_common(1)[0]
            )


        # ====================================================
        # 13. CHECK WHETHER SIGN IS STABLE
        # ====================================================

        if stable_count >= MIN_STABLE_COUNT:

            prediction = stable_prediction

        else:

            prediction = "Stabilizing..."


        # ====================================================
        # 14. GET TULU TRANSLATION
        # ====================================================

        if prediction in tulu_mapping:

            tulu_text = tulu_mapping.get(
                prediction,
                ""
            )

        else:

            tulu_text = ""


        # ====================================================
        # 15. DISPLAY RAW PREDICTION
        # ====================================================

        cv2.putText(
            frame,
            f"Raw: {raw_prediction}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )


        # ====================================================
        # 16. DISPLAY STABLE SIGN
        # ====================================================

        cv2.putText(
            frame,
            f"Sign: {prediction}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )


        # ====================================================
        # 17. DISPLAY CONFIDENCE
        # ====================================================

        cv2.putText(
            frame,
            f"Confidence: {confidence:.1f}%",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )


        # ====================================================
        # 18. DISPLAY STABILITY
        # ====================================================

        cv2.putText(
            frame,
            f"Stable frames: {stable_count}/4",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2
        )


        # ====================================================
        # 19. DISPLAY TULU
        # ====================================================

        if tulu_text:

            cv2.putText(
                frame,
                f"Tulu: {tulu_text}",
                (20, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

        elif prediction == "Stabilizing...":

            cv2.putText(
                frame,
                "Tulu: Hold sign steady",
                (20, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 165, 255),
                2
            )

        else:

            cv2.putText(
                frame,
                "Tulu: Translation unavailable",
                (20, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )


    # ========================================================
    # 20. NO HAND DETECTED
    # ========================================================

    else:

        prediction_history.clear()

        cv2.putText(
            frame,
            "Show your hand",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2
        )


    # ========================================================
    # 21. DISPLAY WEBCAM
    # ========================================================

    cv2.imshow(
        "Sign Language -> Tulu Translator",
        frame
    )


    # ========================================================
    # 22. QUIT
    # ========================================================

    key = cv2.waitKey(1) & 0xFF


    if key == ord("q"):

        break


# ============================================================
# 23. CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

hands.close()

print("\nWebcam stopped.")