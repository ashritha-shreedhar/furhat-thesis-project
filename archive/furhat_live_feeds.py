"""
Read Furhat's live camera and audio feeds.

The camera window should show the Furhat view and detected user IDs.
The terminal reports microphone activity from the audio feed's left channel.

Press q in the camera window or Ctrl+C in the terminal to stop.
"""

import json
import time

import cv2
import numpy as np
import zmq


CAMERA_ENDPOINT = "tcp://192.168.1.4:3000"
AUDIO_ENDPOINT = "tcp://192.168.1.4:3001"


def parse_json_message(data):
    """Try to find and decode a JSON object inside one ZMQ message part."""
    try:
        text = data.decode("utf-8", errors="ignore").strip()
        start = text.find("{")
        end = text.rfind("}")

        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
    except (json.JSONDecodeError, UnicodeDecodeError):
        pass

    return None


def decode_jpeg_message(data):
    """Find and decode JPEG bytes from a ZMQ message part."""
    start = data.find(b"\xff\xd8")
    end = data.rfind(b"\xff\xd9")

    if start < 0 or end < start:
        return None

    jpeg_bytes = data[start:end + 2]
    encoded = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def draw_users(frame, users):
    """Draw Furhat's detected face boxes and user IDs on the image."""
    height, width = frame.shape[:2]

    for user in users:
        box = user.get("bbox", {})
        if not box:
            continue

        x = float(box.get("x", 0))
        y = float(box.get("y", 0))
        box_width = float(box.get("w", 0))
        box_height = float(box.get("h", 0))

        # Furhat may report normalized coordinates or image pixel coordinates.
        if max(abs(x), abs(y), abs(box_width), abs(box_height)) <= 1.5:
            x *= width
            y *= height
            box_width *= width
            box_height *= height

        x1 = int(max(0, x))
        y1 = int(max(0, y))
        x2 = int(min(width - 1, x + box_width))
        y2 = int(min(height - 1, y + box_height))

        user_id = user.get("id", "unknown")
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 80), 2)
        cv2.putText(
            frame,
            f"Furhat user {user_id}",
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 220, 80),
            2,
        )

    return frame


def main():
    context = zmq.Context()

    camera_socket = context.socket(zmq.SUB)
    camera_socket.setsockopt(zmq.SUBSCRIBE, b"")
    camera_socket.setsockopt(zmq.RCVHWM, 2)
    camera_socket.setsockopt(zmq.LINGER, 0)
    camera_socket.connect(CAMERA_ENDPOINT)

    audio_socket = context.socket(zmq.SUB)
    audio_socket.setsockopt(zmq.SUBSCRIBE, b"")
    audio_socket.setsockopt(zmq.RCVHWM, 50)
    audio_socket.setsockopt(zmq.LINGER, 0)
    audio_socket.connect(AUDIO_ENDPOINT)

    poller = zmq.Poller()
    poller.register(camera_socket, zmq.POLLIN)
    poller.register(audio_socket, zmq.POLLIN)

    latest_frame = None
    latest_users = []
    camera_frames = 0
    audio_packets = 0
    microphone_rms_values = []
    last_report_time = time.time()

    print("Connecting to Furhat feeds...")
    print(f"Camera: {CAMERA_ENDPOINT}")
    print(f"Audio:  {AUDIO_ENDPOINT}")
    print("Speak near Furhat and look for the camera window and changing mic RMS.")
    print("Press q in the camera window to stop.")

    try:
        while True:
            events = dict(poller.poll(timeout=50))

            # Read the latest camera data. Furhat publishes JPEG frames and
            # corresponding JSON user metadata on this socket.
            if camera_socket in events:
                parts = camera_socket.recv_multipart()

                for part in parts:
                    possible_frame = decode_jpeg_message(part)

                    if possible_frame is not None:
                        latest_frame = possible_frame
                        camera_frames += 1
                        continue

                    metadata = parse_json_message(part)
                    if metadata and isinstance(metadata.get("users"), list):
                        latest_users = metadata["users"]

            # Read microphone audio. Furhat's audio feed is signed 16-bit,
            # little-endian, 16 kHz stereo PCM. Channel 0 is microphone input.
            if audio_socket in events:
                audio_data = audio_socket.recv()
                audio_packets += 1

                sample_count = len(audio_data) // 2
                if sample_count >= 2:
                    samples = np.frombuffer(
                        audio_data[: sample_count * 2],
                        dtype="<i2",
                    )

                    # Stereo samples alternate left, right, left, right.
                    usable_count = len(samples) - (len(samples) % 2)
                    stereo_samples = samples[:usable_count].reshape(-1, 2)
                    microphone = stereo_samples[:, 0].astype(np.float32)

                    if microphone.size:
                        rms = float(np.sqrt(np.mean(microphone ** 2)))
                        microphone_rms_values.append(rms)

            # Draw the most recent frame and any user boxes received.
            if latest_frame is not None:
                display_frame = draw_users(latest_frame.copy(), latest_users)
                cv2.imshow("Furhat live camera feed", display_frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            # Print a short status line once per second rather than printing
            # every audio packet.
            now = time.time()
            if now - last_report_time >= 1.0:
                average_rms = (
                    sum(microphone_rms_values) / len(microphone_rms_values)
                    if microphone_rms_values
                    else 0.0
                )
                visible_ids = [user.get("id", "?") for user in latest_users]

                print(
                    f"Camera frames: {camera_frames} | "
                    f"Audio packets: {audio_packets} | "
                    f"Mic RMS: {average_rms:.1f} | "
                    f"Visible Furhat user IDs: {visible_ids}"
                )

                camera_frames = 0
                audio_packets = 0
                microphone_rms_values.clear()
                last_report_time = now

    except KeyboardInterrupt:
        print("\nStopping feed monitor...")

    finally:
        camera_socket.close()
        audio_socket.close()
        context.term()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()