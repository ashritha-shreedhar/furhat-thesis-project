"""Create a descriptive comparison of joined session CSV files.

Reads files from analysis_folder/joined_data and writes:
    analysis_folder/session_metrics.csv

This is an exploratory summary, not an inferential statistical analysis.
MediaPipe speaker IDs are candidate labels until checked against video.
"""

import csv
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


ANALYSIS_FOLDER = Path(__file__).resolve().parent
JOINED_FOLDER = ANALYSIS_FOLDER / "joined_data"
OUTPUT_FILE = ANALYSIS_FOLDER / "session_metrics.csv"


def number(value):
    """Convert a CSV value to a finite float, or return None."""
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def timestamp(value):
    """Parse an ISO timestamp, or return None if it is invalid."""
    try:
        return datetime.fromisoformat((value or "").strip())
    except (TypeError, ValueError):
        return None


def condition_for(rows, filename):
    """Get the condition from the CSV, falling back to the filename."""
    for row in rows:
        value = (row.get("condition") or "").strip().lower()
        if value:
            return value

    name = filename.lower()
    if "introvert" in name:
        return "introvert"
    if "extrovert" in name:
        return "extrovert"
    return "unknown"


def speaker_label(row):
    """Return the candidate human ID, if available."""
    candidate = (row.get("mediapipe_candidate_id") or "").strip()
    if candidate:
        return f"User {candidate}"

    speaker_id = (row.get("speaker_id") or "").strip()
    if speaker_id and speaker_id.lower() not in {"unknown", "furhat"}:
        return speaker_id

    return ""


def analyse_session(path):
    """Calculate descriptive measures for one joined session."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    rows.sort(key=lambda row: number(row.get("turn_number")) or 0)

    humans = [
        row for row in rows
        if (row.get("speaker_type") or "").strip().lower() == "human"
    ]
    robots = [
        row for row in rows
        if (row.get("speaker_type") or "").strip().lower() == "robot"
    ]

    human_seconds = sum(number(row.get("duration_seconds")) or 0 for row in humans)
    robot_seconds = sum(number(row.get("duration_seconds")) or 0 for row in robots)
    total_seconds = human_seconds + robot_seconds
    total_turns = len(rows)

    # Count speaking time for IDs available in the joined file.
    seconds_by_speaker = defaultdict(float)
    for row in humans:
        label = speaker_label(row)
        if label:
            seconds_by_speaker[label] += number(row.get("duration_seconds")) or 0

    identified_times = [
        value for value in seconds_by_speaker.values()
        if value > 0
    ]

    # Normalised Shannon entropy: higher values indicate a more even
    # distribution among the speakers that were identified.
    equality_entropy = ""
    if len(identified_times) >= 2:
        total_identified = sum(identified_times)
        proportions = [value / total_identified for value in identified_times]
        entropy = -sum(p * math.log(p) for p in proportions)
        equality_entropy = entropy / math.log(len(proportions))

    candidate_turns = sum(
        bool((row.get("mediapipe_candidate_id") or "").strip())
        for row in humans
    )
    candidate_shares = [
        value for row in humans
        if (value := number(row.get("mediapipe_candidate_share"))) is not None
    ]

    # Transitions and robot response timing are derived from adjacent logged turns.
    transitions = Counter()
    response_latencies = []
    negative_latency_count = 0

    for previous, current in zip(rows, rows[1:]):
        previous_type = (previous.get("speaker_type") or "").strip().title()
        current_type = (current.get("speaker_type") or "").strip().title()
        transitions[f"{previous_type}->{current_type}"] += 1

        if previous_type == "Human" and current_type == "Robot":
            human_end = timestamp(previous.get("end_time"))
            robot_start = timestamp(current.get("start_time"))

            if human_end and robot_start:
                latency = (robot_start - human_end).total_seconds()
                response_latencies.append(latency)
                if latency < 0:
                    negative_latency_count += 1

    mean_latency = (
        statistics.mean(response_latencies)
        if response_latencies else ""
    )
    mean_candidate_share = (
        statistics.mean(candidate_shares)
        if candidate_shares else ""
    )

    return {
        "session_file": path.name,
        "condition": condition_for(rows, path.name),
        "total_turns": total_turns,
        "human_turns": len(humans),
        "robot_turns": len(robots),
        "robot_turn_share": (
            len(robots) / total_turns if total_turns else ""
        ),
        "human_speaking_seconds": round(human_seconds, 2),
        "robot_speaking_seconds": round(robot_seconds, 2),
        "robot_speaking_time_share": (
            robot_seconds / total_seconds if total_seconds else ""
        ),
        "identified_human_speakers": len(identified_times),
        "speaking_time_entropy": (
            round(equality_entropy, 4)
            if equality_entropy != "" else ""
        ),
        "human_turns_with_candidate_id": candidate_turns,
        "candidate_id_coverage": (
            candidate_turns / len(humans) if humans else ""
        ),
        "mean_candidate_frame_share": (
            round(mean_candidate_share, 4)
            if mean_candidate_share != "" else ""
        ),
        "human_to_human_transitions": transitions["Human->Human"],
        "human_to_robot_transitions": transitions["Human->Robot"],
        "robot_to_human_transitions": transitions["Robot->Human"],
        "robot_to_robot_transitions": transitions["Robot->Robot"],
        "mean_robot_response_latency_seconds": (
            round(mean_latency, 3) if mean_latency != "" else ""
        ),
        "negative_logged_latency_count": negative_latency_count,
    }


def main():
    files = sorted(JOINED_FOLDER.glob("*_mediapipe_joined.csv"))

    if not files:
        print(f"No joined CSV files found in:\n{JOINED_FOLDER}")
        return

    summaries = [analyse_session(path) for path in files]

    columns = list(summaries[0].keys())
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summaries)

    print(f"Sessions summarised: {len(summaries)}")
    print(f"Session metrics saved to:\n{OUTPUT_FILE}")

    # Print simple condition averages for orientation. These are descriptive
    # only and should not be interpreted as statistical evidence.
    by_condition = defaultdict(list)
    for summary in summaries:
        by_condition[summary["condition"]].append(summary)

    print("\nDescriptive averages by condition:")
    for condition, sessions in sorted(by_condition.items()):
        print(f"\n{condition} (n={len(sessions)} session(s))")

        for metric in (
            "robot_turn_share",
            "human_speaking_seconds",
            "robot_speaking_seconds",
            "robot_speaking_time_share",
            "speaking_time_entropy",
            "mean_robot_response_latency_seconds",
        ):
            values = [
                number(session[metric])
                for session in sessions
                if session[metric] != ""
            ]
            if values:
                print(f"  {metric}: {statistics.mean(values):.3f}")

    print(
        "\nReminder: candidate IDs and timing-derived measures need checking "
        "against the recordings. Session averages are descriptive; they are "
        "not significance tests."
    )


if __name__ == "__main__":
    main()