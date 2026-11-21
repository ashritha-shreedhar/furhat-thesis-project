"""
Summarise one controller + MediaPipe joined CSV.

Reports session-level conversation measures and speaking-time equality
among the human speakers detected in that file.

Note: MediaPipe candidate IDs still need to be checked against video
before being treated as verified speaker identities.
"""

import csv
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


def as_float(value):
    """Convert a CSV value to float, or return None if it is unusable."""
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def as_datetime(value):
    """Read an ISO-formatted timestamp from the CSV."""
    try:
        return datetime.fromisoformat(value.strip())
    except (AttributeError, TypeError, ValueError):
        return None


def human_speaker_id(row):
    """
    Use the joined MediaPipe candidate ID for human turns.
    Fall back to speaker_id only when the candidate field is empty.
    """
    candidate_id = row.get("mediapipe_candidate_id", "").strip()

    if candidate_id:
        return f"User {candidate_id}"

    speaker_id = row.get("speaker_id", "").strip()

    if speaker_id and speaker_id.lower() not in {"unknown", "furhat"}:
        return speaker_id

    return None


def main():
    csv_path = input("Paste the path to the joined CSV: ").strip().strip('"')

    if not Path(csv_path).is_file():
        print(f"File not found: {csv_path}")
        return

    with open(csv_path, newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)

    if not rows:
        print("The CSV has no data rows.")
        return

    # Sort turns by turn_number so transition calculations use conversation order.
    rows.sort(key=lambda row: int(row.get("turn_number") or 0))

    human_rows = [
        row for row in rows
        if row.get("speaker_type", "").strip().lower() == "human"
    ]
    robot_rows = [
        row for row in rows
        if row.get("speaker_type", "").strip().lower() == "robot"
    ]

    total_turns = len(rows)
    human_seconds = sum(as_float(row.get("duration_seconds")) or 0 for row in human_rows)
    robot_seconds = sum(as_float(row.get("duration_seconds")) or 0 for row in robot_rows)
    total_speaking_seconds = human_seconds + robot_seconds

    print("\n--- Session summary ---")
    print("Turns analysed:", total_turns)
    print("Human turns:", len(human_rows))
    print("Robot turns:", len(robot_rows))

    if total_turns:
        print(f"Robot share of turns: {len(robot_rows) / total_turns:.1%}")

    print(f"Human speaking time: {human_seconds:.1f} seconds")
    print(f"Robot speaking time: {robot_seconds:.1f} seconds")

    if total_speaking_seconds:
        print(
            "Robot share of speaking time: "
            f"{robot_seconds / total_speaking_seconds:.1%}"
        )

    # Count MediaPipe assignment coverage and aggregate speaking time per ID.
    seconds_by_speaker = defaultdict(float)
    turns_by_speaker = Counter()
    human_turns_with_candidate = 0
    candidate_shares = []

    for row in human_rows:
        speaker_id = human_speaker_id(row)
        duration = as_float(row.get("duration_seconds")) or 0

        if row.get("mediapipe_candidate_id", "").strip():
            human_turns_with_candidate += 1

        share = as_float(row.get("mediapipe_candidate_share"))
        if share is not None:
            candidate_shares.append(share)

        if speaker_id:
            seconds_by_speaker[speaker_id] += duration
            turns_by_speaker[speaker_id] += 1

    print("\nHuman speaking time by detected speaker:")
    if seconds_by_speaker:
        for speaker_id, seconds in sorted(seconds_by_speaker.items()):
            print(
                f"  {speaker_id}: {seconds:.1f} seconds "
                f"across {turns_by_speaker[speaker_id]} turns"
            )
    else:
        print("  No usable human speaker IDs were found.")

    if human_rows:
        coverage = human_turns_with_candidate / len(human_rows)
        print(
            "MediaPipe candidate coverage: "
            f"{human_turns_with_candidate}/{len(human_rows)} "
            f"human turns ({coverage:.1%})"
        )

    if candidate_shares:
        average_share = sum(candidate_shares) / len(candidate_shares)
        print(f"Mean candidate frame share: {average_share:.3f}")

    # Normalised Shannon entropy: 0 means one speaker has all speaking time;
    # 1 means speaking time is evenly distributed among the detected speakers.
    positive_times = [
        seconds for seconds in seconds_by_speaker.values()
        if seconds > 0
    ]

    print("\nSpeaking-time equality:")
    if len(positive_times) >= 2:
        total = sum(positive_times)
        proportions = [seconds / total for seconds in positive_times]
        entropy = -sum(p * math.log(p) for p in proportions)
        normalised_entropy = entropy / math.log(len(proportions))

        print(
            f"Normalised Shannon entropy among "
            f"{len(positive_times)} detected human speakers: "
            f"{normalised_entropy:.3f}"
        )

        if len(positive_times) != 3:
            print(
                "This is not a three-student equality result: "
                f"the file contains {len(positive_times)} detected human speakers."
            )
    else:
        print(
            "Not calculated: at least two identified human speakers "
            "with speaking time are required."
        )

    # Count transitions and calculate robot response timing only when a robot
    # turn immediately follows a human turn.
    transitions = Counter()
    response_latencies = []
    overlaps = 0

    for previous, current in zip(rows, rows[1:]):
        previous_type = previous.get("speaker_type", "").strip().title()
        current_type = current.get("speaker_type", "").strip().title()

        transitions[(previous_type, current_type)] += 1

        if previous_type == "Human" and current_type == "Robot":
            human_end = as_datetime(previous.get("end_time", ""))
            robot_start = as_datetime(current.get("start_time", ""))

            if human_end and robot_start:
                latency = (robot_start - human_end).total_seconds()
                response_latencies.append(latency)

                if latency < 0:
                    overlaps += 1

    print("\nTurn transitions:")
    for pair in [
        ("Human", "Human"),
        ("Human", "Robot"),
        ("Robot", "Human"),
        ("Robot", "Robot"),
    ]:
        print(f"  {pair[0]} -> {pair[1]}: {transitions[pair]}")

    if response_latencies:
        average_latency = sum(response_latencies) / len(response_latencies)
        print(
            "Average robot response latency after a human turn: "
            f"{average_latency:.2f} seconds"
        )
        print(
            "Robot starts before the immediately preceding human turn ends: "
            f"{overlaps} times"
        )
    else:
        print("Robot response latency was not available from these timestamps.")


if __name__ == "__main__":
    main()