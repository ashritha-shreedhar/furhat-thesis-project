"""
Live Furhat mouth-movement prototype with CSV logging.

For each camera frame, this script:
1. Reads the people and user IDs provided by Furhat.
2. Uses MediaPipe to measure each visible person's mouth movement.
3. Compares that movement with the microphone activity.
4. Displays a provisional speaker candidate.
5. Saves the measurements to a CSV file.
6. Publishes the latest status to mediapipe_data/mediapipe_live_state.json
   so the Furhat controller can read it.

The candidate and overlap labels are prototype estimates, not validated
speaker identification. No audio or video is saved.

Press q in the video window or Ctrl+C in Terminal to stop.
"""

import csv
import json
import os
import time
import urllib.request
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import zmq


# Furhat external camera and audio feed addresses.
CAMERA_ENDPOINT = "tcp://192.168.1.6:3000"
AUDIO_ENDPOINT = "tcp://192.168.1.6:3001"

# The audio feed provides 16 kHz stereo PCM.
SAMPLE_RATE = 16000

# Provisional microphone threshold. Adjust it to the lab environment.
MIC_RMS_THRESHOLD = 220

# Mouth movement is calculated from the last second of face-landmark readings.
MOUTH_HISTORY_SECONDS = 1.0
MIN_MOUTH_FRAMES = 5

# Provisional threshold for marking a user's mouth movement as a candidate.
# Validate and adjust this using a synchronized recording.
MIN_MOUTH_MOTION_FOR_CANDIDATE = 0.20

# The MediaPipe model file is saved beside this script.
MODEL_PATH = Path(__file__).resolve().parent / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

# Save CSV recordings and the shared status file in the project-level folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FOLDER = PROJECT_ROOT / "mediapipe_data"
LIVE_STATE_PATH = DATA_FOLDER / "mediapipe_live_state.json"


def write_live_state(
    running,
    mic_active=False,
    candidate_ids=None,
    possible_overlap=False,
    mic_rms=0.0,
    frame_number=0,
):
    """Publish the latest MediaPipe status for the Furhat controller."""
    state = {
        "updated_at_epoch": time.time(),
        "running": running,
        "mic_active": bool(mic_active),
        "candidate_user_ids": sorted(candidate_ids or []),
        "possible_overlap": bool(possible_overlap),
        "mic_rms": round(float(mic_rms), 2),
        "frame_number": frame_number,
    }

    # Write to a temporary file, then replace the old one. This prevents
    # another program from reading a partly written JSON file.
    temporary_path = LIVE_STATE_PATH.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(state), encoding="utf-8")
    os.replace(temporary_path, LIVE_STATE_PATH)


def ensure_model_file():
    """Download the MediaPipe face-landmarker model if it is not present."""
    if MODEL_PATH.exists():
        return

    print("Downloading the MediaPipe face-landmarker model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"Model downloaded to: {MODEL_PATH}")


def parse_json_message(data):
    """Try to decode Furhat's JSON metadata from a ZMQ message part."""
    try:
        text = data.decode("utf-8", errors="ignore").strip()
        start = text.find("{")
        end = text.rfind("}")

        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])

    except (UnicodeDecodeError, json.JSONDecodeError):
        pass

    return None


def decode_jpeg_message(data):
    """Find and decode a JPEG image contained in a ZMQ message part."""
    start = data.find(b"\xff\xd8")
    end = data.rfind(b"\xff\xd9")

    if start < 0 or end < start:
        return None

    encoded = np.frombuffer(data[start : end + 2], dtype=np.uint8)
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def get_user_box(user, frame_shape):
    """
    Convert a Furhat user's bounding box into pixel coordinates.

    Returns:
        (x, y, width, height), or None if no usable box is available.
    """
    box = user.get("bbox") or {}

    if not all(key in box for key in ("x", "y", "w", "h")):
        return None

    x = float(box["x"])
    y = float(box["y"])
    width = float(box["w"])
    height = float(box["h"])

    frame_height, frame_width = frame_shape[:2]

    # Furhat may provide normalized coordinates between 0 and 1.
    if max(abs(x), abs(y), abs(width), abs(height)) <= 1.5:
        x *= frame_width
        y *= frame_height
        width *= frame_width
        height *= frame_height

    if width < 10 or height < 10:
        return None

    return x, y, width, height


def crop_user_face(frame, user):
    """Crop a Furhat-detected face with a small margin around it."""
    box = get_user_box(user, frame.shape)

    if box is None:
        return None

    x, y, width, height = box

    # Add a margin so the crop includes the lips and lower face.
    margin_x = width * 0.18
    margin_y = height * 0.20

    x1 = int(max(0, x - margin_x))
    y1 = int(max(0, y - margin_y))
    x2 = int(min(frame.shape[1], x + width + margin_x))
    y2 = int(min(frame.shape[0], y + height + margin_y))

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    return crop


def mouth_opening_ratio(landmarks):
    """
    Estimate how open the mouth is from MediaPipe face landmarks.

    The lip gap is divided by mouth width to reduce sensitivity to face size.
    This measurement alone does not determine whether someone is speaking.
    """
    upper_lip = np.array([landmarks[13].x, landmarks[13].y])
    lower_lip = np.array([landmarks[14].x, landmarks[14].y])
    left_corner = np.array([landmarks[61].x, landmarks[61].y])
    right_corner = np.array([landmarks[291].x, landmarks[291].y])

    opening = np.linalg.norm(upper_lip - lower_lip)
    width = np.linalg.norm(left_corner - right_corner)

    if width < 1e-6:
        return None

    return float(opening / width)


def calculate_mouth_motion(history, now):
    """
    Calculate mouth movement per second from recent opening measurements.

    A higher value means the mouth opening changed more during the recent
    window. This is a movement score, not a speech probability.
    """
    recent = [
        (timestamp, ratio)
        for timestamp, ratio in history
        if now - timestamp <= MOUTH_HISTORY_SECONDS
    ]

    if len(recent) < MIN_MOUTH_FRAMES:
        return None, None

    ratios = np.array([ratio for _, ratio in recent], dtype=np.float32)
    duration = max(recent[-1][0] - recent[0][0], 0.1)

    movement_per_second = float(np.abs(np.diff(ratios)).sum() / duration)
    latest_opening = float(ratios[-1])

    return latest_opening, movement_per_second


def drain_audio_socket(audio_socket, audio_chunks):
    """Read queued audio packets and keep the microphone's left channel."""
    packets_read = 0

    while audio_socket.poll(timeout=0, flags=zmq.POLLIN):
        data = audio_socket.recv()

        # Each stereo sample pair contains two 16-bit values: 4 bytes total.
        usable_bytes = len(data) - (len(data) % 4)

        if usable_bytes < 4:
            continue

        stereo = np.frombuffer(
            data[:usable_bytes],
            dtype="<i2",
        ).reshape(-1, 2)

        # The Furhat feed tested earlier used the left channel for the mic.
        microphone = stereo[:, 0].copy()

        if microphone.size:
            audio_chunks.append(microphone)
            packets_read += 1

    return packets_read


def calculate_mic_rms(audio_chunks):
    """Calculate microphone RMS from the most recent 0.4 seconds."""
    if not audio_chunks:
        return 0.0

    samples = np.concatenate(list(audio_chunks))
    samples = samples[-int(SAMPLE_RATE * 0.4) :]

    if samples.size == 0:
        return 0.0

    return float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))


def draw_overlay(
    frame,
    users,
    latest_metrics,
    candidate_ids,
    mic_rms,
    status,
):
    """Draw visible Furhat IDs and mouth readings on the camera frame."""
    for user in users:
        user_id = str(user.get("id", "unknown"))
        box = get_user_box(user, frame.shape)

        if box is None:
            continue

        x, y, width, height = box
        x1 = int(max(0, x))
        y1 = int(max(0, y))
        x2 = int(min(frame.shape[1] - 1, x + width))
        y2 = int(min(frame.shape[0] - 1, y + height))

        metrics = latest_metrics.get(user_id)

        if metrics is None:
            label = f"User {user_id}: measuring..."
        else:
            opening, movement = metrics
            label = (
                f"User {user_id}: "
                f"open {opening:.3f}, movement {movement:.3f}"
            )

        if user_id in candidate_ids:
            color = (0, 220, 80)
            label = "CANDIDATE | " + label
        else:
            color = (0, 190, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            label,
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
        )

    cv2.putText(
        frame,
        f"Mic RMS: {mic_rms:.0f} | {status}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )

    return frame


def write_frame_rows(
    writer,
    csv_file,
    frame_number,
    frame_timestamp,
    users,
    metrics,
    mic_rms,
    candidate_id,
    candidate_ids,
    possible_overlap,
):
    """
    Write one row per visible Furhat user for this camera frame.

    candidate_user_id keeps the original strongest-candidate field.
    candidate_user_ids stores every user passing the movement threshold.
    possible_overlap is a provisional flag, not proof of overlapping speech.
    """
    timestamp_text = datetime.now().astimezone().isoformat(
        timespec="milliseconds"
    )
    elapsed_seconds = round(frame_timestamp, 3)
    mic_active = mic_rms >= MIC_RMS_THRESHOLD
    visible_user_count = len(users)
    candidate_ids_text = "|".join(sorted(candidate_ids))

    if not users:
        writer.writerow(
            {
                "timestamp": timestamp_text,
                "frame_number": frame_number,
                "elapsed_seconds": elapsed_seconds,
                "furhat_user_id": "",
                "visible_user_count": visible_user_count,
                "mic_rms": round(mic_rms, 2),
                "mic_active": mic_active,
                "mouth_opening_ratio": "",
                "mouth_motion_per_second": "",
                "candidate_user_id": candidate_id or "",
                "candidate_user_ids": candidate_ids_text,
                "candidate_count": len(candidate_ids),
                "is_candidate": False,
                "possible_overlap": possible_overlap,
            }
        )
        csv_file.flush()
        return

    for user in users:
        user_id = str(user.get("id", "unknown"))
        user_metrics = metrics.get(user_id)

        if user_metrics is None:
            opening = ""
            movement = ""
        else:
            opening = round(user_metrics[0], 5)
            movement = round(user_metrics[1], 5)

        writer.writerow(
            {
                "timestamp": timestamp_text,
                "frame_number": frame_number,
                "elapsed_seconds": elapsed_seconds,
                "furhat_user_id": user_id,
                "visible_user_count": visible_user_count,
                "mic_rms": round(mic_rms, 2),
                "mic_active": mic_active,
                "mouth_opening_ratio": opening,
                "mouth_motion_per_second": movement,
                "candidate_user_id": candidate_id or "",
                "candidate_user_ids": candidate_ids_text,
                "candidate_count": len(candidate_ids),
                "is_candidate": user_id in candidate_ids,
                "possible_overlap": possible_overlap,
            }
        )

    # Flush each frame so recent measurements survive if the script is stopped.
    csv_file.flush()


def main():
    ensure_model_file()

    # Analyze one face inside each Furhat user crop. The loop below processes
    # every user in Furhat's list for the current frame.
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
    )

    landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    context = zmq.Context()

    camera_socket = context.socket(zmq.SUB)
    camera_socket.setsockopt(zmq.SUBSCRIBE, b"")
    camera_socket.setsockopt(zmq.RCVHWM, 2)
    camera_socket.setsockopt(zmq.LINGER, 0)
    camera_socket.connect(CAMERA_ENDPOINT)

    audio_socket = context.socket(zmq.SUB)
    audio_socket.setsockopt(zmq.SUBSCRIBE, b"")
    audio_socket.setsockopt(zmq.RCVHWM, 500)
    audio_socket.setsockopt(zmq.LINGER, 0)
    audio_socket.connect(AUDIO_ENDPOINT)

    poller = zmq.Poller()
    poller.register(camera_socket, zmq.POLLIN)
    poller.register(audio_socket, zmq.POLLIN)

    # Keep a separate mouth history for each Furhat user ID.
    mouth_history = defaultdict(lambda: deque(maxlen=40))
    audio_chunks = deque(maxlen=400)

    pending_frame = None
    pending_users = None
    latest_frame = None
    latest_users = []
    latest_metrics = {}
    candidate_id = None
    candidate_ids = set()
    possible_overlap = False
    status = "Waiting for Furhat feeds..."
    frame_number = 0
    start_time = time.monotonic()

    DATA_FOLDER.mkdir(parents=True, exist_ok=True)

    session_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = DATA_FOLDER / f"mouth_activity_{session_stamp}.csv"

    csv_file = open(csv_path, "w", newline="", encoding="utf-8")

    fieldnames = [
        "timestamp",
        "frame_number",
        "elapsed_seconds",
        "furhat_user_id",
        "visible_user_count",
        "mic_rms",
        "mic_active",
        "mouth_opening_ratio",
        "mouth_motion_per_second",
        "candidate_user_id",
        "candidate_user_ids",
        "candidate_count",
        "is_candidate",
        "possible_overlap",
    ]

    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    csv_file.flush()

    # Create/update the live status file for the controller.
    write_live_state(running=True)

    print("MediaPipe mouth-movement tracker is running.")
    print(f"Camera: {CAMERA_ENDPOINT}")
    print(f"Audio:  {AUDIO_ENDPOINT}")
    print(f"CSV log: {csv_path}")
    print(f"Live state: {LIVE_STATE_PATH}")
    print("Keep Furhat's camera and audio feeds enabled.")
    print("Speak, pause, and compare candidates with the visible IDs.")
    print("Press q in the video window or Ctrl+C in Terminal to stop.")

    last_console_report = time.monotonic()

    try:
        while True:
            events = dict(poller.poll(timeout=20))
            new_camera_frame = False
            frame_timestamp = time.monotonic()

            if camera_socket in events:
                parts = camera_socket.recv_multipart()

                for part in parts:
                    image = decode_jpeg_message(part)

                    if image is not None:
                        pending_frame = image
                        continue

                    metadata = parse_json_message(part)

                    if metadata and isinstance(metadata.get("users"), list):
                        pending_users = metadata["users"]

                # Analyze only when both image and its user metadata are present.
                if pending_frame is not None and pending_users is not None:
                    latest_frame = pending_frame
                    latest_users = pending_users
                    latest_metrics = {}
                    frame_timestamp = time.monotonic()
                    frame_number += 1
                    new_camera_frame = True

                    for user in latest_users:
                        user_id = str(user.get("id", "unknown"))
                        crop = crop_user_face(latest_frame, user)

                        if crop is None:
                            continue

                        rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                        mp_image = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=rgb_crop,
                        )

                        result = landmarker.detect(mp_image)

                        if not result.face_landmarks:
                            continue

                        ratio = mouth_opening_ratio(result.face_landmarks[0])

                        if ratio is None:
                            continue

                        mouth_history[user_id].append((frame_timestamp, ratio))
                        opening, movement = calculate_mouth_motion(
                            mouth_history[user_id],
                            frame_timestamp,
                        )

                        if opening is not None and movement is not None:
                            latest_metrics[user_id] = (opening, movement)

                    pending_frame = None
                    pending_users = None

            if audio_socket in events:
                drain_audio_socket(audio_socket, audio_chunks)

            now = time.monotonic()
            mic_rms = calculate_mic_rms(audio_chunks)
            mic_active = mic_rms >= MIC_RMS_THRESHOLD

            # Keep all users passing the movement threshold; don't discard
            # people just because another person has a higher score.
            candidate_ids = set()

            if mic_active:
                for user_id, (opening, movement) in latest_metrics.items():
                    if movement >= MIN_MOUTH_MOTION_FOR_CANDIDATE:
                        candidate_ids.add(user_id)

            # Preserve the strongest candidate in the original CSV field.
            candidate_id = None
            if candidate_ids:
                candidate_id = max(
                    candidate_ids,
                    key=lambda user_id: latest_metrics[user_id][1],
                )

            # A possible overlap means at least two users pass the threshold
            # while the microphone is active.
            possible_overlap = mic_active and len(candidate_ids) >= 2

            # Publish current floor estimate so the controller can read it.
            write_live_state(
                running=True,
                mic_active=mic_active,
                candidate_ids=candidate_ids,
                possible_overlap=possible_overlap,
                mic_rms=mic_rms,
                frame_number=frame_number,
            )

            if possible_overlap:
                status = (
                    "Possible overlap: "
                    + ", ".join(sorted(candidate_ids))
                )
            elif candidate_id is not None:
                status = f"Mic active; candidate user {candidate_id}"
            elif mic_active:
                status = "Mic active; no mouth-motion candidate"
            else:
                status = "No clear mic activity"

            # Log only once for each newly received camera frame.
            if new_camera_frame:
                write_frame_rows(
                    writer=writer,
                    csv_file=csv_file,
                    frame_number=frame_number,
                    frame_timestamp=frame_timestamp - start_time,
                    users=latest_users,
                    metrics=latest_metrics,
                    mic_rms=mic_rms,
                    candidate_id=candidate_id,
                    candidate_ids=candidate_ids,
                    possible_overlap=possible_overlap,
                )

            if latest_frame is not None:
                display = draw_overlay(
                    latest_frame.copy(),
                    latest_users,
                    latest_metrics,
                    candidate_ids,
                    mic_rms,
                    status,
                )
                cv2.imshow("Furhat mouth-movement tracker", display)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if now - last_console_report >= 1.0:
                printable = {
                    user_id: {
                        "opening": round(values[0], 3),
                        "movement": round(values[1], 3),
                    }
                    for user_id, values in latest_metrics.items()
                }

                print(
                    f"Mic RMS: {mic_rms:.0f} | "
                    f"Candidates: "
                    f"{', '.join(sorted(candidate_ids)) or 'none'} | "
                    f"Possible overlap: {possible_overlap} | "
                    f"Mouth readings by Furhat ID: {printable}"
                )
                last_console_report = now

    except KeyboardInterrupt:
        print("\nStopping mouth-movement tracker...")

    finally:
        # Mark feed as stopped so the controller will not trust stale data.
        write_live_state(running=False)
        csv_file.close()
        camera_socket.close()
        audio_socket.close()
        context.term()
        landmarker.close()
        cv2.destroyAllWindows()
        print(f"CSV log saved to: {csv_path}")
        print(f"Live state saved to: {LIVE_STATE_PATH}")


if __name__ == "__main__":
    main()