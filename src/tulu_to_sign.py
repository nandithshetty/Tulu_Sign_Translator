import pandas as pd
import random
import subprocess
from pathlib import Path


# ============================================================
# 1. FILE PATHS
# ============================================================

MAPPING_FILE = Path("tulu_sign_mapping.csv")


# ============================================================
# 2. LOAD MAPPING
# ============================================================

mapping_df = pd.read_csv(MAPPING_FILE)

print("Tulu → Sign mapping loaded successfully.")


# ============================================================
# 3. FUNCTION TO FIND SIGN
# ============================================================

def find_sign(user_text):

    user_text = user_text.strip().lower()

    for _, row in mapping_df.iterrows():

        tulu_text = row["tulu"]

        # Skip empty translations
        if pd.isna(tulu_text):
            continue

        if user_text == str(tulu_text).strip().lower():

            return row["sign_label"], row["folder"]

    return None, None


# ============================================================
# 4. PLAY SIGN VIDEO
# ============================================================

def play_video(folder):

    folder_path = Path(folder)

    # Find MOV and MP4 files (deduplicating case-insensitive matches on Windows)
    raw_videos = list(folder_path.glob("*.MOV")) + list(folder_path.glob("*.mov")) + \
                 list(folder_path.glob("*.MP4")) + list(folder_path.glob("*.mp4"))
    seen = set()
    videos = []
    for v in raw_videos:
        if v.resolve() not in seen:
            seen.add(v.resolve())
            videos.append(v)

    if not videos:

        print("No sign-language videos found.")
        return

    # Select one video randomly
    selected_video = random.choice(videos)

    print("\nPlaying:")
    print(selected_video)

    # Open the video using Windows default video player
    subprocess.Popen(
        ["start", "", str(selected_video)],
        shell=True
    )


# ============================================================
# 5. MAIN PROGRAM
# ============================================================

print("\n==============================================")
print("TULU → SIGN LANGUAGE TRANSLATOR")
print("==============================================")

print("\nAvailable Tulu phrases:")

for _, row in mapping_df.iterrows():

    if not pd.isna(row["tulu"]):

        print(
            f"  - {row['tulu']}"
        )


while True:

    print("\n----------------------------------------------")

    user_text = input(
        "Enter Tulu phrase (or type 'exit'): "
    )

    if user_text.lower() == "exit":

        print("Translator closed.")
        break


    # Find corresponding sign

    sign_label, folder = find_sign(user_text)


    if sign_label is None:

        print(
            "Sorry, this Tulu phrase is not available "
            "in the current sign dataset."
        )

        continue


    print("\nSign found!")

    print(
        f"English concept: "
        f"{mapping_df.loc[mapping_df['sign_label'] == sign_label, 'english'].iloc[0]}"
    )

    print(
        f"Sign class: {sign_label}"
    )


    # Play corresponding video

    play_video(folder)