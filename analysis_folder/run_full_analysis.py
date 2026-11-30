"""Create descriptive analysis files from joined Furhat and MediaPipe sessions.

Input:
    analysis_folder/joined_data/*_mediapipe_joined.csv

Outputs:
    analysis_folder/analysis_results/turn_level_analysis.csv
    analysis_folder/analysis_results/speaker_participation.csv
    analysis_folder/analysis_results/session_metrics.csv
    analysis_folder/analysis_results/condition_summary.csv
    analysis_folder/speaker_label_template.csv

Optional manual speaker-label file:
    analysis_folder/speaker_labels.csv

Columns for speaker_labels.csv:
    session_file,turn_number,verified_speaker_id

This script produces descriptive summaries. It does not run significance
tests, and MediaPipe IDs remain candidate IDs unless manually verified.
"""

import csv
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


ANALYSIS_FOLDER = Path(__file__).resolve().parent
JOINED_FOLDER = ANALYSIS_FOLDER / "joined_data"
RESULTS_FOLDER = ANALYSIS_FOLDER / "analysis_results"
LABEL_FILE = ANALYSIS_FOLDER / "speaker_labels.csv"
LABEL_TEMPLATE = ANALYSIS_FOLDER / "speaker_label_template.csv"


def to_number(value):
    """Convert a value to a finite number, or return None."""
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def to_timestamp(value):
    """Parse an ISO timestamp, or return None if it is invalid."""
    try:
        return datetime.fromisoformat((value or "").strip())
    except (TypeError, ValueError):
        return None


def condition_for(rows, filename):
    """Read the condition from the CSV, falling back to its filename."""
    for row in rows:
        condition = (row.get("condition") or "").strip().lower()
        if condition:
            return condition

    filename = filename.lower()
    if "introvert" in filename:
        return "introvert"
    if "extrovert" in filename:
        return "extrovert"
    return "unknown"


def candidate_ids_for(row):
    """Keep all candidate IDs available in this joined turn."""
    ids = {
        item.strip()
        for item in (row.get("mediapipe_candidate_ids") or "").split("|")
        if item.strip()
    }

    single_id = (row.get("mediapipe_candidate_id") or "").strip()
    if single_id:
        ids.add(single_id)

    # Older joined CSVs may have the ID only in speaker_id.
    speaker_id = (row.get("speaker_id") or "").strip()
    if speaker_id.startswith("FurhatUser_"):
        ids.add(speaker_id.removeprefix("FurhatUser_"))

    return sorted(ids)


def load_manual_labels():
    """Load manually verified speaker IDs, if the user has supplied them."""
    labels = {}

    if not LABEL_FILE.exists():
        return labels

    with LABEL_FILE.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            session = (row.get("session_file") or "").strip()
            turn_number = (row.get("turn_number") or "").strip()
            verified_id = (row.get("verified_speaker_id") or "").strip()

            if session and turn_number and verified_id:
                labels[(session, turn_number)] = verified_id

    return labels


def write_label_template(sessions):
    """Create a video-review template without overwriting an existing one."""
    if LABEL_TEMPLATE.exists():
        return

    with LABEL_TEMPLATE.open("w", newline="", encoding="utf-8") as file:
        columns = [
            "session_file",
            "condition",
            "turn_number",
            "start_time",
            "end_time",
            "candidate_ids",
            "transcript",
            "verified_speaker_id",
        ]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for session in sessions:
            for row in session["rows"]:
                if row["speaker_type"] != "Human":
                    continue

                writer.writerow({
                    "session_file": session["filename"],
                    "condition": session["condition"],
                    "turn_number": row.get("turn_number", ""),
                    "start_time": row.get("start_time", ""),
                    "end_time": row.get("end_time", ""),
                    "candidate_ids": "|".join(candidate_ids_for(row)),
                    "transcript": row.get("transcript", ""),
                    "verified_speaker_id": "",
                })


def load_sessions():
    """Read and sort every joined session CSV."""
    files = sorted(JOINED_FOLDER.glob("*_mediapipe_joined.csv"))
    sessions = []

    for path in files:
        with path.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))

        rows.sort(key=lambda row: to_number(row.get("turn_number")) or 0)

        sessions.append({
            "filename": path.name,
            "condition": condition_for(rows, path.name),
            "rows": rows,
        })

    return sessions


def calculate_entropy(counts):
    """Calculate normalised Shannon entropy for positive counts."""
    positive = [count for count in counts if count > 0]
    if len(positive) < 2:
        return ""

    total = sum(positive)
    proportions = [count / total for count in positive]
    entropy = -sum(p * math.log(p) for p in proportions)
    return entropy / math.log(len(positive))


def analyse_sessions(sessions, manual_labels):
    turn_output = []
    speaker_output = []
    session_output = []
    transition_output = []

    for session in sessions:
        filename = session["filename"]
        condition = session["condition"]
        rows = session["rows"]

        # Per-speaker turn and speaking-time totals for this session.
        speaker_turns = Counter()
        speaker_seconds = defaultdict(float)
        identity_sources = {}

        human_turns = 0
        robot_turns = 0
        human_seconds = 0.0
        robot_seconds = 0.0
        candidate_turns = 0
        verified_turns = 0
        response_latencies = []
        negative_latency_count = 0
        transitions = Counter()

        labelled_rows = []

        for row in rows:
            speaker_type = (row.get("speaker_type") or "").strip().title()
            duration = to_number(row.get("duration_seconds")) or 0.0
            turn_number = (row.get("turn_number") or "").strip()
            candidate_ids = candidate_ids_for(row)
            candidate_id = (row.get("mediapipe_candidate_id") or "").strip()

            if not candidate_id and candidate_ids:
                candidate_id = candidate_ids[0]

            if speaker_type == "Robot":
                speaker_label = "Furhat"
                identity_source = "robot"
                robot_turns += 1
                robot_seconds += duration

            elif speaker_type == "Human":
                human_turns += 1
                human_seconds += duration

                verified_id = manual_labels.get((filename, turn_number), "")
                if verified_id:
                    speaker_label = verified_id
                    identity_source = "manually verified"
                    verified_turns += 1
                elif candidate_id:
                    speaker_label = f"FurhatUser_{candidate_id}"
                    identity_source = "MediaPipe candidate"
                    candidate_turns += 1
                else:
                    speaker_label = "Unknown"
                    identity_source = "unknown"

            else:
                speaker_label = speaker_type or "Unknown"
                identity_source = "unknown"

            speaker_turns[speaker_label] += 1
            speaker_seconds[speaker_label] += duration
            identity_sources[speaker_label] = identity_source

            labelled = {
                "session_file": filename,
                "condition": condition,
                "turn_number": turn_number,
                "speaker_type": speaker_type,
                "analysis_speaker_id": speaker_label,
                "identity_source": identity_source,
                "mediapipe_candidate_id": candidate_id,
                "mediapipe_candidate_ids": "|".join(candidate_ids),
                "mediapipe_candidate_counts": row.get(
                    "mediapipe_candidate_counts", ""
                ),
                "mediapipe_candidate_share": row.get(
                    "mediapipe_candidate_share", ""
                ),
                "mediapipe_possible_overlap_frames": row.get(
                    "mediapipe_possible_overlap_frames", ""
                ),
                "mediapipe_max_simultaneous_candidates": row.get(
                    "mediapipe_max_simultaneous_candidates", ""
                ),
                "start_time": row.get("start_time", ""),
                "end_time": row.get("end_time", ""),
                "duration_seconds": duration,
                "transcript": row.get("transcript", ""),
            }
            turn_output.append(labelled)
            labelled_rows.append(labelled)

        total_turns = len(rows)
        total_speaking_seconds = human_seconds + robot_seconds

        # Transitions and robot response latency use consecutive logged turns.
        for previous, current in zip(rows, rows[1:]):
            previous_type = (previous.get("speaker_type") or "").strip().title()
            current_type = (current.get("speaker_type") or "").strip().title()

            previous_turn = (previous.get("turn_number") or "").strip()
            current_turn = (current.get("turn_number") or "").strip()

            previous_id = (
                "Furhat"
                if previous_type == "Robot"
                else manual_labels.get((filename, previous_turn), "")
                or (
                    f"FurhatUser_{candidate_ids_for(previous)[0]}"
                    if candidate_ids_for(previous)
                    else "Unknown"
                )
            )
            current_id = (
                "Furhat"
                if current_type == "Robot"
                else manual_labels.get((filename, current_turn), "")
                or (
                    f"FurhatUser_{candidate_ids_for(current)[0]}"
                    if candidate_ids_for(current)
                    else "Unknown"
                )
            )

            pair = f"{previous_id} -> {current_id}"
            transitions[pair] += 1

            if previous_type == "Human" and current_type == "Robot":
                human_end = to_timestamp(previous.get("end_time"))
                robot_start = to_timestamp(current.get("start_time"))

                if human_end and robot_start:
                    latency = (robot_start - human_end).total_seconds()
                    response_latencies.append(latency)
                    if latency < 0:
                        negative_latency_count += 1

        for pair, count in sorted(transitions.items()):
            transition_output.append({
                "session_file": filename,
                "condition": condition,
                "transition": pair,
                "count": count,
                "identity_basis": (
                    "verified where manually labelled; otherwise candidate IDs"
                ),
            })

        for speaker_label in sorted(speaker_turns):
            speaker_output.append({
                "session_file": filename,
                "condition": condition,
                "speaker_id": speaker_label,
                "identity_source": identity_sources[speaker_label],
                "turn_count": speaker_turns[speaker_label],
                "speaking_seconds": round(speaker_seconds[speaker_label], 3),
                "share_of_all_turns": (
                    speaker_turns[speaker_label] / total_turns
                    if total_turns else ""
                ),
                "share_of_speaking_time": (
                    speaker_seconds[speaker_label] / total_speaking_seconds
                    if total_speaking_seconds else ""
                ),
            })

        # Equality is calculated only from manually verified human IDs.
        verified_seconds = defaultdict(float)
        verified_turn_counts = defaultdict(int)
        for turn in labelled_rows:
            if (
                turn["speaker_type"] == "Human"
                and turn["identity_source"] == "manually verified"
            ):
                verified_id = turn["analysis_speaker_id"]
                verified_seconds[verified_id] += turn["duration_seconds"]
                verified_turn_counts[verified_id] += 1

        verified_speakers = sorted(verified_seconds)
        human_time_entropy = ""
        human_turn_entropy = ""

        if len(verified_speakers) == 3:
            human_time_entropy = calculate_entropy(
                [verified_seconds[speaker] for speaker in verified_speakers]
            )
            human_turn_entropy = calculate_entropy(
                [verified_turn_counts[speaker] for speaker in verified_speakers]
            )

        mean_latency = (
            statistics.mean(response_latencies)
            if response_latencies else ""
        )
        median_latency = (
            statistics.median(response_latencies)
            if response_latencies else ""
        )

        # Old joined files may not have overlap fields. Leave overlap metrics
        # unavailable rather than interpreting missing information as zero.
        overlap_values = [
            to_number(row.get("mediapipe_possible_overlap_frames"))
            for row in rows
            if row.get("mediapipe_possible_overlap_frames", "") != ""
        ]
        overlap_available = bool(overlap_values)

        session_output.append({
            "session_file": filename,
            "condition": condition,
            "total_turns": total_turns,
            "human_turns": human_turns,
            "robot_turns": robot_turns,
            "robot_turn_share": (
                robot_turns / total_turns if total_turns else ""
            ),
            "human_speaking_seconds": round(human_seconds, 3),
            "robot_speaking_seconds": round(robot_seconds, 3),
            "robot_speaking_time_share": (
                robot_seconds / total_speaking_seconds
                if total_speaking_seconds else ""
            ),
            "human_turns_with_candidate_id": candidate_turns,
            "human_turns_manually_verified": verified_turns,
            "manually_verified_human_speakers": len(verified_speakers),
            "verified_human_time_entropy": human_time_entropy,
            "verified_human_turn_entropy": human_turn_entropy,
            "robot_after_human_latency_count": len(response_latencies),
            "mean_robot_response_latency_seconds": (
                round(mean_latency, 3) if mean_latency != "" else ""
            ),
            "median_robot_response_latency_seconds": (
                round(median_latency, 3) if median_latency != "" else ""
            ),
            "negative_logged_latency_count": negative_latency_count,
            "overlap_data_available": overlap_available,
            "possible_overlap_frame_count": (
                sum(overlap_values) if overlap_available else ""
            ),
        })

    return turn_output, speaker_output, session_output, transition_output


def write_csv(path, rows):
    """Write dictionaries to CSV, including a header for empty outputs."""
    if not rows:
        print(f"No rows to write for {path.name}")
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_condition_summary(session_rows):
    """Summarise session-level descriptive averages by condition."""
    metrics = [
        "robot_turn_share",
        "human_speaking_seconds",
        "robot_speaking_seconds",
        "robot_speaking_time_share",
        "verified_human_time_entropy",
        "verified_human_turn_entropy",
        "mean_robot_response_latency_seconds",
    ]

    grouped = defaultdict(list)
    for row in session_rows:
        grouped[row["condition"]].append(row)

    summary = []
    for condition, sessions in sorted(grouped.items()):
        output = {
            "condition": condition,
            "session_count": len(sessions),
        }

        for metric in metrics:
            values = [
                to_number(session[metric])
                for session in sessions
                if session[metric] != ""
            ]
            output[f"{metric}_mean"] = (
                round(statistics.mean(values), 4) if values else ""
            )
            output[f"{metric}_sessions_with_data"] = len(values)

        summary.append(output)

    return summary


def main():
    if not JOINED_FOLDER.is_dir():
        print(f"Joined-data folder not found:\n{JOINED_FOLDER}")
        return

    sessions = load_sessions()
    if not sessions:
        print(f"No joined session CSVs found in:\n{JOINED_FOLDER}")
        return

    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    write_label_template(sessions)
    manual_labels = load_manual_labels()

    turn_rows, speaker_rows, session_rows, transition_rows = analyse_sessions(
        sessions,
        manual_labels,
    )

    write_csv(RESULTS_FOLDER / "turn_level_analysis.csv", turn_rows)
    write_csv(RESULTS_FOLDER / "speaker_participation.csv", speaker_rows)
    write_csv(RESULTS_FOLDER / "session_metrics.csv", session_rows)
    write_csv(RESULTS_FOLDER / "transition_counts.csv", transition_rows)
    write_csv(
        RESULTS_FOLDER / "condition_summary.csv",
        make_condition_summary(session_rows),
    )

    print(f"\nSessions analysed: {len(sessions)}")
    print(f"Results saved in:\n{RESULTS_FOLDER}")
    print(f"Speaker-label review template:\n{LABEL_TEMPLATE}")

    print(
        "\nThese are descriptive results. Candidate Furhat IDs are not "
        "verified student identities. Human equality measures are calculated "
        "only when three manually verified human IDs are present."
    )
    print(
        "Overlap figures are available only when the joined CSV contains "
        "overlap measurements from a MediaPipe file that recorded them."
    )


if __name__ == "__main__":
    main()