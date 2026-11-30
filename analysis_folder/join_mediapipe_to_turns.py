"""Join a Furhat conversation-turn CSV with a MediaPipe CSV.

For each human conversation turn, this script:
- keeps the most frequent candidate Furhat ID as the turn's main speaker ID;
- preserves every candidate ID seen during the turn;
- records candidate counts and possible-overlap frames.

The original input files are not changed. The joined output is saved in
analysis_folder/joined_data.
"""

import csv
from collections import Counter
from datetime import datetime
from pathlib import Path


def read_path(prompt):
    """Read a pasted path, allowing optional surrounding quotes."""
    return Path(input(prompt).strip().strip('"').strip("'")).expanduser()


def parse_timestamp(value):
    """Parse an ISO timestamp, returning None if it is invalid."""
    if not value:
        return None

    try:
        return datetime.fromisoformat(value.strip())
    except (TypeError, ValueError):
        return None


def parse_ids(value):
    """Read pipe-separated IDs, for example '0|1'."""
    return {
        item.strip()
        for item in (value or "").split("|")
        if item.strip()
    }


def is_true(value):
    """Recognise common true values from CSV files."""
    return str(value or "").strip().lower() in {"true", "1", "yes"}


def load_mediapipe_frames(path):
    """Load MediaPipe rows and combine rows belonging to the same frame."""
    frames_by_number = {}

    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            frame_number = (row.get("frame_number") or "").strip()
            frame_key = frame_number or (row.get("timestamp") or "").strip()

            if not frame_key:
                continue

            frame = frames_by_number.setdefault(
                frame_key,
                {
                    "timestamp": parse_timestamp(row.get("timestamp", "")),
                    "candidate_ids": set(),
                    "possible_overlap": False,
                },
            )

            # Newer MediaPipe files store all IDs passing the movement
            # threshold. Older files may contain only the strongest ID.
            frame["candidate_ids"].update(
                parse_ids(row.get("candidate_user_ids", ""))
            )

            single_id = (row.get("candidate_user_id") or "").strip()
            if single_id:
                frame["candidate_ids"].add(single_id)

            frame["possible_overlap"] |= is_true(
                row.get("possible_overlap", "")
            )

    return list(frames_by_number.values())


def candidates_for_turn(turn_start, turn_end, frames):
    """Summarise candidate IDs and overlap flags within one turn's times."""
    if turn_start is None or turn_end is None:
        return {
            "main_id": "",
            "all_ids": "",
            "main_id_frames": 0,
            "frames_in_turn": 0,
            "candidate_share": "",
            "counts_by_id": "",
            "possible_overlap_frames": 0,
            "max_simultaneous_candidates": 0,
        }

    frames_in_turn = [
        frame for frame in frames
        if frame["timestamp"] is not None
        and turn_start <= frame["timestamp"] <= turn_end
    ]

    candidate_frame_counts = Counter()
    overlap_frames = 0
    max_simultaneous = 0

    for frame in frames_in_turn:
        ids_in_frame = frame["candidate_ids"]
        max_simultaneous = max(max_simultaneous, len(ids_in_frame))

        for user_id in ids_in_frame:
            candidate_frame_counts[user_id] += 1

        if frame["possible_overlap"] and len(ids_in_frame) >= 2:
            overlap_frames += 1

    if not candidate_frame_counts:
        return {
            "main_id": "",
            "all_ids": "",
            "main_id_frames": 0,
            "frames_in_turn": len(frames_in_turn),
            "candidate_share": "",
            "counts_by_id": "",
            "possible_overlap_frames": overlap_frames,
            "max_simultaneous_candidates": max_simultaneous,
        }

    # Keep the most frequently flagged ID as the main ID for this turn.
    # If counts tie, choose the lower numeric ID where possible.
    def id_sort_key(user_id):
        try:
            return (0, int(user_id))
        except ValueError:
            return (1, user_id)

    highest_count = max(candidate_frame_counts.values())
    tied_ids = [
        user_id for user_id, count in candidate_frame_counts.items()
        if count == highest_count
    ]
    main_id = sorted(tied_ids, key=id_sort_key)[0]

    candidate_frames = sum(candidate_frame_counts.values())
    candidate_share = highest_count / candidate_frames if candidate_frames else ""

    all_ids = sorted(candidate_frame_counts, key=id_sort_key)
    counts_by_id = sorted(candidate_frame_counts.items(), key=lambda item: id_sort_key(item[0]))

    return {
        "main_id": main_id,
        "all_ids": "|".join(all_ids),
        "main_id_frames": highest_count,
        "frames_in_turn": len(frames_in_turn),
        "candidate_share": f"{candidate_share:.3f}",
        "counts_by_id": "|".join(
            f"{user_id}:{count}" for user_id, count in counts_by_id
        ),
        "possible_overlap_frames": overlap_frames,
        "max_simultaneous_candidates": max_simultaneous,
    }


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

    added_columns = [
        "mediapipe_candidate_id",
        "mediapipe_candidate_ids",
        "mediapipe_candidate_frames",
        "mediapipe_frames_in_turn",
        "mediapipe_candidate_share",
        "mediapipe_candidate_counts",
        "mediapipe_possible_overlap_frames",
        "mediapipe_max_simultaneous_candidates",
    ]
    output_columns = original_columns + [
        column for column in added_columns
        if column not in original_columns
    ]

    human_turns = 0
    turns_with_main_id = 0
    turns_with_multiple_ids = 0
    turns_with_possible_overlap = 0

    for row in conversation_rows:
        is_human = (
            (row.get("speaker_type") or "").strip().lower() == "human"
        )

        if not is_human:
            for column in added_columns:
                row[column] = ""
            continue

        human_turns += 1
        match = candidates_for_turn(
            parse_timestamp(row.get("start_time", "")),
            parse_timestamp(row.get("end_time", "")),
            frames,
        )

        row["mediapipe_candidate_id"] = match["main_id"]
        row["mediapipe_candidate_ids"] = match["all_ids"]
        row["mediapipe_candidate_frames"] = (
            match["main_id_frames"] or ""
        )
        row["mediapipe_frames_in_turn"] = match["frames_in_turn"] or ""
        row["mediapipe_candidate_share"] = match["candidate_share"]
        row["mediapipe_candidate_counts"] = match["counts_by_id"]
        row["mediapipe_possible_overlap_frames"] = (
            match["possible_overlap_frames"]
        )
        row["mediapipe_max_simultaneous_candidates"] = (
            match["max_simultaneous_candidates"] or ""
        )

        if match["main_id"]:
            # Preserve Furhat's original tracked ID; do not rename it
            # as a real student identity.
            row["speaker_id"] = f"FurhatUser_{match['main_id']}"
            turns_with_main_id += 1
        else:
            row["speaker_id"] = "Unknown"

        if len(parse_ids(match["all_ids"])) > 1:
            turns_with_multiple_ids += 1

        if match["possible_overlap_frames"] > 0:
            turns_with_possible_overlap += 1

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
    print(f"Human turns with a main candidate ID: {turns_with_main_id}")
    print(f"Turns with multiple IDs across the turn: {turns_with_multiple_ids}")
    print(f"Turns containing possible-overlap frames: {turns_with_possible_overlap}")
    print(f"Joined CSV saved to:\n{output_path}")
    print(
        "\nThe joined CSV keeps Furhat IDs as candidate labels. "
        "Check them against video before treating them as verified speakers."
    )


if __name__ == "__main__":
    main()