"""
Join a Furhat conversation-turn CSV with a separate MediaPipe CSV.

For each human turn, this script finds MediaPipe candidate IDs recorded
between that turn's start_time and end_time. It assigns the most frequent
candidate to the turn and writes a new joined CSV.

The original input CSV files are not changed.
"""

import csv
from collections import Counter
from datetime import datetime
from pathlib import Path


def read_path(prompt):
    """Read a pasted file path, allowing optional surrounding quotes."""
    return Path(input(prompt).strip().strip('"').strip("'")).expanduser()


def parse_timestamp(value):
    """Parse an ISO timestamp, returning None if it is invalid."""
    if not value:
        return None

    try:
        return datetime.fromisoformat(value.strip())
    except ValueError:
        return None


def load_mediapipe_frames(path):
    """
    Read MediaPipe rows and group them by camera frame number.

    The CSV may contain one row per visible face, so grouping by frame
    avoids counting the same frame multiple times.
    """
    frames = {}

    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            timestamp = parse_timestamp(row.get("timestamp", ""))
            if timestamp is None:
                continue

            frame_number = row.get("frame_number", "").strip()
            frame_key = frame_number or row.get("timestamp", "").strip()

            candidate_id = row.get("candidate_user_id", "").strip()

            # The candidate is shared across visible-user rows for a frame.
            frames[frame_key] = {
                "timestamp": timestamp,
                "candidate_id": candidate_id,
            }

    return list(frames.values())


def match_candidate(turn_start, turn_end, frames):
    """Return the most frequent candidate ID inside a turn's time range."""
    if turn_start is None or turn_end is None:
        return "", 0, 0, ""

    frames_in_turn = [
        frame
        for frame in frames
        if turn_start <= frame["timestamp"] <= turn_end
    ]

    candidates = [
        frame["candidate_id"]
        for frame in frames_in_turn
        if frame["candidate_id"]
    ]

    if not candidates:
        return "", 0, len(frames_in_turn), ""

    counts = Counter(candidates)
    winning_id, winning_count = counts.most_common(1)[0]
    share = winning_count / len(candidates)

    return (
        winning_id,
        winning_count,
        len(frames_in_turn),
        f"{share:.3f}",
    )


def main():
    conversation_path = read_path(
        "Paste the full path to the Furhat conversation-turn CSV: "
    )
    mediapipe_path = read_path(
        "Paste the full path to the MediaPipe CSV: "
    )

    if not conversation_path.is_file():
        print(f"Conversation CSV not found: {conversation_path}")
        return

    if not mediapipe_path.is_file():
        print(f"MediaPipe CSV not found: {mediapipe_path}")
        return

    frames = load_mediapipe_frames(mediapipe_path)

    with conversation_path.open(
        newline="",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)
        original_columns = reader.fieldnames or []
        conversation_rows = list(reader)

    extra_columns = [
        "mediapipe_candidate_id",
        "mediapipe_candidate_frames",
        "mediapipe_frames_in_turn",
        "mediapipe_candidate_share",
    ]

    output_columns = original_columns + [
        column for column in extra_columns
        if column not in original_columns
    ]

    human_turns = 0
    matched_turns = 0

    for row in conversation_rows:
        is_human = row.get("speaker_type", "").strip().lower() == "human"

        # Keep robot rows unchanged and leave the extra fields empty.
        if not is_human:
            row["mediapipe_candidate_id"] = ""
            row["mediapipe_candidate_frames"] = ""
            row["mediapipe_frames_in_turn"] = ""
            row["mediapipe_candidate_share"] = ""
            continue

        human_turns += 1
        start = parse_timestamp(row.get("start_time", ""))
        end = parse_timestamp(row.get("end_time", ""))

        candidate_id, candidate_frames, total_frames, share = match_candidate(
            start,
            end,
            frames,
        )

        row["mediapipe_candidate_id"] = candidate_id
        row["mediapipe_candidate_frames"] = candidate_frames or ""
        row["mediapipe_frames_in_turn"] = total_frames or ""
        row["mediapipe_candidate_share"] = share

        if candidate_id:
            # Make clear this is Furhat's tracked user ID, not a person's name.
            row["speaker_id"] = f"FurhatUser_{candidate_id}"
            matched_turns += 1

    output_folder = Path(__file__).resolve().parent / "joined_data"
    output_folder.mkdir(parents=True, exist_ok=True)

    output_path = output_folder / (
        f"{conversation_path.stem}_mediapipe_joined.csv"
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=output_columns)
        writer.writeheader()
        writer.writerows(conversation_rows)

    print("\nJoin complete.")
    print(f"Human turns: {human_turns}")
    print(f"Human turns with a MediaPipe candidate: {matched_turns}")
    print(f"Joined CSV saved to: {output_path}")


if __name__ == "__main__":
    main()