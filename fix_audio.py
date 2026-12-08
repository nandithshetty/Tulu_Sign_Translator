from pathlib import Path

app_file = Path("app/app.py")
source = app_file.read_text(encoding="utf-8")

anchor = "            proc = ctx.video_processor\n"
patch = """            proc = ctx.video_processor
            if proc.new_detection_event:
                proc.new_detection_event = False
                if proc.is_verified and proc.tulu_text:
                    auto_audio_path = generate_tulu_audio(proc.tulu_text)
                    if auto_audio_path and auto_audio_path.exists():
                        render_browser_audio_player(
                            auto_audio_path.read_bytes(),
                            play_id=f"auto_{int(time.time() * 1000)}",
                            autoplay=True,
                        )
"""

if source.count(anchor) != 1:
    raise SystemExit("STOP: Expected code location not found exactly once. App unchanged.")

if "if proc.new_detection_event:" in source:
    raise SystemExit("STOP: Automatic playback patch may already exist. App unchanged.")

backup = Path("app/app_before_audio_fix.py")
if not backup.exists():
    raise SystemExit("STOP: Backup not found. App unchanged.")

app_file.write_text(source.replace(anchor, patch, 1), encoding="utf-8")
print("SUCCESS: Automatic audio trigger added.")