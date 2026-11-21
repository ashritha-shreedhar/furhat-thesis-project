"""
Laptop webcam + microphone mouth-activity prototype.

This is a separate prototype from mediapipe_mouth_activity.py.
It does not change or connect to Furhat's camera feed.

What it does:
- Reads video from the laptop's default webcam.
- Finds faces with MediaPipe Face Landmarker.
- Gives visible faces temporary labels such as P1 and P2.
- Measures mouth-opening changes for each face.
- Compares mouth movement with laptop-microphone activity.
- Shows a provisional active-speaker candidate on screen.
- Writes one CSV sample per second.

Important:
- P1/P2 are temporary tracking labels, not Furhat user IDs.
- The candidate is an experimental estimate, not validated speaker ID.
- This script does not yet send its candidate to the Furhat controller.
- Audio and video are not saved.

Press q in the video window or Ctrl+C in Terminal to stop.
"""

import csv
import threading
import time
import urllib.request
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd


# =========================================================
# 1. SETTINGS YOU MAY ADJUST
# =========================================================

# 0 usually means the laptop's built-in/default webcam.
CAMERA_INDEX = 0

# Convert the microphone RMS to a 16-bit-like scale so the threshold
# is easier to interpret. Adjust MIC_RMS_THRESHOLD after observing it.
MIC_RMS_THRESHOLD = 220

# Provisional mouth-motion threshold. It may need calibration.
MOUTH_MOTION_THRESHOLD = 0.20

# Keep the last second of mouth measurements for each temporary person ID.
MOUTH_HISTORY_SECONDS = 1.0
MIN_MOUTH_FRAMES = 5

# A face can move this far and still be matched to its previous temporary ID.
# This is a fraction of the camera frame's diagonal.
MAX_TRACK_DISTANCE_FRACTION = 0.18

# Keep an unseen person's temporary ID briefly in case face detection misses
# them for a frame or two.
TRACK_FORGIVENESS_SECONDS = 2.0

# Save one CSV sample every second, rather than every camera frame.
CSV_SAMPLE_INTERVAL_SECONDS = 1.0


# =========================================================
# 2. MODEL AND OUTPUT PATHS
# =========================================================

# The MediaPipe model is kept beside this new script.
MODEL_PATH = Path(__file__).resolve().parent / "face_landmarker.task"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

# Keep this CSV separate from the Furhat conversation CSVs.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FOLDER = PROJECT_ROOT / "mediapipe_data"


# =========================================================
# 3. MICROPHONE BUFFER
# =========================================================

# The audio callback runs on PortAudio's audio thread. A lock protects the
# short rolling buffer while the main video loop reads from it.
audio_lock = threading.Lock()
audio_chunks = deque(maxlen=80)


def microphone_callback(indata, frames, time_info, status):
    """Store a copy of each laptop-microphone chunk."""

    if status:
        # Avoid printing from the audio callback; it must stay quick.
        return

    if indata is None or len(indata) == 0:
        return

    mono_audio = indata[:, 0].copy()

    with audio_lock:
        audio_chunks.append(mono_audio)


def get_microphone_rms(sample_rate):
    """
    Calculate RMS from approximately the last 0.4 seconds of microphone audio.

    The returned value is scaled to resemble 16-bit PCM RMS values.
    """

    with audio_lock:
        if not audio_chunks:
            return 0.0

        samples = np.concatenate(list(audio_chunks))

    recent_sample_count = max(1, int(sample_rate * 0.4))
    samples = samples[-recent_sample_count:]

    if samples.size == 0:
        return 0.0

    # sounddevice supplies float audio around -1.0 to +1.0.
    rms_float = float(
        np.sqrt(np.mean(np.square(samples.astype(np.float32))))
    )

    return rms_float * 32768.0


# =========================================================
# 4. MEDIA PIPE MODEL SETUP
# =========================================================

def ensure_model_file():
    """Download the Face Landmarker model if the file is not present."""

    if MODEL_PATH.exists():
        return

    print("Downloading the MediaPipe face-landmarker model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"Model downloaded to: {MODEL_PATH}")


# =========================================================
# 5. FACE AND MOUTH MEASUREMENTS
# =========================================================

def get_face_details(landmarks, frame_width, frame_height):
    """
    Get a pixel bounding box, face center, and mouth-opening ratio.

    Landmark coordinates are normalized by MediaPipe to the range 0–1.
    """

    xs = np.array([point.x for point in landmarks], dtype=np.float32)
    ys = np.array([point.y for point in landmarks], dtype=np.float32)

    x1 = int(max(0, np.min(xs) * frame_width))
    y1 = int(max(0, np.min(ys) * frame_height))
    x2 = int(min(frame_width - 1, np.max(xs) * frame_width))
    y2 = int(min(frame_height - 1, np.max(ys) * frame_height))

    if x2 <= x1 or y2 <= y1:
        return None

    # Use the lip landmarks to estimate the current opening.
    upper_lip = np.array([landmarks[13].x, landmarks[13].y])
    lower_lip = np.array([landmarks[14].x, landmarks[14].y])
    left_corner = np.array([landmarks[61].x, landmarks[61].y])
    right_corner = np.array([landmarks[291].x, landmarks[291].y])

    lip_gap = np.linalg.norm(upper_lip - lower_lip)
    mouth_width = np.linalg.norm(left_corner - right_corner)

    if mouth_width < 1e-6:
        return None

    opening_ratio = float(lip_gap / mouth_width)

    return {
        "bbox": (x1, y1, x2, y2),
        "center": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
        "opening": opening_ratio,
    }


def assign_temporary_person_ids(faces, tracks, next_person_number, now, frame_shape):
    """
    Match each current face to the nearest recent face center.

    These IDs are only temporary visual tracks. They do not identify a
    person's real identity and are not Furhat user IDs.
    """

    frame_height, frame_width = frame_shape[:2]
    frame_diagonal = float(np.hypot(frame_width, frame_height))
    max_distance = frame_diagonal * MAX_TRACK_DISTANCE_FRACTION

    possible_matches = []

    for face_index, face in enumerate(faces):
        face_x, face_y = face["center"]

        for person_id, track in tracks.items():
            track_x, track_y = track["center"]
            distance = float(np.hypot(face_x - track_x, face_y - track_y))

            if distance <= max_distance:
                possible_matches.append(
                    (distance, face_index, person_id)
                )

    # Greedily assign the nearest face-track pairs without reusing either.
    possible_matches.sort(key=lambda item: item[0])
    face_to_person = {}
    assigned_faces = set()
    assigned_people = set()

    for distance, face_index, person_id in possible_matches:
        if face_index in assigned_faces or person_id in assigned_people:
            continue

        face_to_person[face_index] = person_id
        assigned_faces.add(face_index)
        assigned_people.add(person_id)

    # Give a new temporary label to any unmatched face.
    for face_index in range(len(faces)):
        if face_index not in face_to_person:
            next_person_number += 1
            face_to_person[face_index] = f"P{next_person_number}"

    # Update face tracks with their latest centers and timestamps.
    for face_index, face in enumerate(faces):
        person_id = face_to_person[face_index]
        tracks[person_id] = {
            "center": face["center"],
            "last_seen": now,
        }
        face["person_id"] = person_id

    # Remove tracks that have been absent for too long.
    expired_ids = [
        person_id
        for person_id, track in tracks.items()
        if now - track["last_seen"] > TRACK_FORGIVENESS_SECONDS
    ]

    for person_id in expired_ids:
        del tracks[person_id]

    return faces, next_person_number


def calculate_mouth_motion(history, now):
    """Calculate recent mouth-opening change per second."""

    recent = [
        (timestamp, opening)
        for timestamp, opening in history
        if now - timestamp <= MOUTH_HISTORY_SECONDS
    ]

    if len(recent) < MIN_MOUTH_FRAMES:
        return None, None

    openings = np.array(
        [opening for _, opening in recent],
        dtype=np.float32,
    )

    duration = max(recent[-1][0] - recent[0][0], 0.1)
    movement_per_second = float(
        np.abs(np.diff(openings)).sum() / duration
    )

    return float(openings[-1]), movement_per_second


# =========================================================
# 6. DRAW CAMERA WINDOW
# =========================================================

def draw_overlay(frame, faces, mic_rms, mic_active, candidate_id):
    """Draw face boxes and current mouth-motion readings."""

    for face in faces:
        x1, y1, x2, y2 = face["bbox"]
        person_id = face["person_id"]
        opening = face.get("opening")
        movement = face.get("movement")

        if person_id == candidate_id:
            color = (0, 220, 80)
            prefix = "CANDIDATE | "
        else:
            color = (0, 190, 255)
            prefix = ""

        if opening is None or movement is None:
            label = f"{prefix}{person_id}: measuring..."
        else:
            label = (
                f"{prefix}{person_id}: "
                f"open {opening:.3f}, movement {movement:.3f}"
            )

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            label,
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    if candidate_id:
        status = f"MIC ACTIVE | possible speaker: {candidate_id}"
        status_color = (0, 220, 80)
    elif mic_active:
        status = "MIC ACTIVE | waiting for mouth movement"
        status_color = (0, 190, 255)
    else:
        status = "Waiting for microphone activity"
        status_color = (255, 255, 255)

    cv2.putText(
        frame,
        f"Mic RMS: {mic_rms:.0f} | {status}",
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        status_color,
        2,
    )

    cv2.putText(
        frame,
        "Temporary face labels; press q to stop",
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1,
    )

    return frame


# =========================================================
# 7. CSV LOGGING
# =========================================================

def write_sample_rows(
    writer,
    csv_file,
    elapsed_seconds,
    faces,
    visible_face_count,
    mic_rms,
    candidate_id,
):
    """Write one row per visible face, once per configured interval."""

    timestamp_text = datetime.now().astimezone().isoformat(
        timespec="milliseconds"
    )
    mic_active = mic_rms >= MIC_RMS_THRESHOLD

    if not faces:
        writer.writerow(
            {
                "timestamp": timestamp_text,
                "elapsed_seconds": round(elapsed_seconds, 2),
                "local_person_id": "",
                "visible_face_count": visible_face_count,
                "mic_rms": round(mic_rms, 2),
                "mic_active": mic_active,
                "mouth_opening_ratio": "",
                "mouth_motion_per_second": "",
                "candidate_local_person_id": candidate_id or "",
            }
        )
        csv_file.flush()
        return

    for face in faces:
        opening = face.get("opening")
        movement = face.get("movement")

        writer.writerow(
            {
                "timestamp": timestamp_text,
                "elapsed_seconds": round(elapsed_seconds, 2),
                "local_person_id": face["person_id"],
                "visible_face_count": visible_face_count,
                "mic_rms": round(mic_rms, 2),
                "mic_active": mic_active,
                "mouth_opening_ratio": (
                    round(opening, 5) if opening is not None else ""
                ),
                "mouth_motion_per_second": (
                    round(movement, 5) if movement is not None else ""
                ),
                "candidate_local_person_id": candidate_id or "",
            }
        )

    csv_file.flush()


# =========================================================
# 8. MAIN CAMERA AND MICROPHONE LOOP
# =========================================================

def main():
    ensure_model_file()

    # OpenCV reads directly from the laptop webcam.
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        raise RuntimeError(
            f"Could not open laptop camera index {CAMERA_INDEX}. "
            "Check macOS camera permission for VS Code or Terminal."
        )

    # Ask for a reasonable camera size. The webcam may choose a different size.
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    device_info = sd.query_devices(kind="input")
    microphone_channels = int(device_info["max_input_channels"])

    if microphone_channels < 1:
        camera.release()
        raise RuntimeError(
            "No laptop microphone input device is available."
        )

    sample_rate = int(device_info["default_samplerate"])

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=5,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    DATA_FOLDER.mkdir(parents=True, exist_ok=True)

    session_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = DATA_FOLDER / (
        f"laptop_camera_mouth_activity_{session_stamp}.csv"
    )

    csv_columns = [
        "timestamp",
        "elapsed_seconds",
        "local_person_id",
        "visible_face_count",
        "mic_rms",
        "mic_active",
        "mouth_opening_ratio",
        "mouth_motion_per_second",
        "candidate_local_person_id",
    ]

    csv_file = open(
        csv_path,
        mode="w",
        newline="",
        encoding="utf-8",
    )
    writer = csv.DictWriter(csv_file, fieldnames=csv_columns)
    writer.writeheader()
    csv_file.flush()

    # Store mouth histories and temporary face positions.
    mouth_history = defaultdict(lambda: deque(maxlen=50))
    tracks = {}
    next_person_number = 0

    start_time = time.monotonic()
    last_csv_sample_time = start_time
    last_console_report = start_time
    last_video_timestamp_ms = -1

    print("Laptop webcam MediaPipe prototype is running.")
    print(f"Camera index: {CAMERA_INDEX}")
    print(f"Microphone: {device_info['name']}")
    print(f"Microphone sample rate: {sample_rate}")
    print(f"CSV log: {csv_path}")
    print("No Furhat camera settings or feeds are being changed.")
    print("Temporary labels such as P1 are not Furhat user IDs.")
    print("Press q in the video window or Ctrl+C in Terminal to stop.")

    try:
        # This stream reads the laptop microphone while the camera loop runs.
        with sd.InputStream(
            device=None,
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            callback=microphone_callback,
        ):
            while True:
                success, frame = camera.read()

                if not success:
                    print("Could not read a frame from the laptop camera.")
                    time.sleep(0.05)
                    continue

                now = time.monotonic()
                elapsed = now - start_time
                frame_height, frame_width = frame.shape[:2]

                # MediaPipe VIDEO timestamps must increase strictly.
                timestamp_ms = int(elapsed * 1000)
                timestamp_ms = max(timestamp_ms, last_video_timestamp_ms + 1)
                last_video_timestamp_ms = timestamp_ms

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )

                # Get face measurements from the current video frame.
                current_faces = []

                for landmarks in result.face_landmarks:
                    details = get_face_details(
                        landmarks,
                        frame_width,
                        frame_height,
                    )

                    if details is not None:
                        current_faces.append(details)

                # Attach temporary labels by matching face positions across frames.
                current_faces, next_person_number = assign_temporary_person_ids(
                    current_faces,
                    tracks,
                    next_person_number,
                    now,
                    frame.shape,
                )

                latest_metrics = {}

                for face in current_faces:
                    person_id = face["person_id"]
                    mouth_history[person_id].append(
                        (now, face["opening"])
                    )

                    opening, movement = calculate_mouth_motion(
                        mouth_history[person_id],
                        now,
                    )

                    face["opening"] = opening
                    face["movement"] = movement

                    if opening is not None and movement is not None:
                        latest_metrics[person_id] = (opening, movement)

                mic_rms = get_microphone_rms(sample_rate)
                mic_active = mic_rms >= MIC_RMS_THRESHOLD

                candidate_id = None

                # Only nominate someone when the microphone is active and
                # there is enough measured mouth movement.
                if mic_active and latest_metrics:
                    eligible_people = {
                        person_id: values
                        for person_id, values in latest_metrics.items()
                        if values[1] >= MOUTH_MOTION_THRESHOLD
                    }

                    if eligible_people:
                        candidate_id = max(
                            eligible_people,
                            key=lambda person_id: eligible_people[person_id][1],
                        )

                # Write a compact sample periodically, not on every frame.
                if (
                    now - last_csv_sample_time
                    >= CSV_SAMPLE_INTERVAL_SECONDS
                ):
                    write_sample_rows(
                        writer=writer,
                        csv_file=csv_file,
                        elapsed_seconds=elapsed,
                        faces=current_faces,
                        visible_face_count=len(current_faces),
                        mic_rms=mic_rms,
                        candidate_id=candidate_id,
                    )
                    last_csv_sample_time = now

                display = draw_overlay(
                    frame.copy(),
                    current_faces,
                    mic_rms,
                    mic_active,
                    candidate_id,
                )

                cv2.imshow("Laptop camera mouth-activity prototype", display)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                if now - last_console_report >= 1.0:
                    readings = {
                        face["person_id"]: {
                            "opening": (
                                round(face["opening"], 3)
                                if face.get("opening") is not None
                                else None
                            ),
                            "movement": (
                                round(face["movement"], 3)
                                if face.get("movement") is not None
                                else None
                            ),
                        }
                        for face in current_faces
                    }

                    print(
                        f"Mic RMS: {mic_rms:.0f} | "
                        f"Candidate: {candidate_id or 'none'} | "
                        f"Faces: {readings}"
                    )
                    last_console_report = now

    except KeyboardInterrupt:
        print("\nStopping laptop-camera prototype...")

    finally:
        csv_file.close()
        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()

        print(f"CSV log saved to: {csv_path}")


if __name__ == "__main__":
    main()