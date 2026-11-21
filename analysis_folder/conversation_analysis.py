import csv
import math
from datetime import datetime
from pathlib import Path


def parse_time(value):
    """Convert an ISO timestamp from the CSV into a datetime."""
    if not value:
        return None

    try:
        return datetime.fromisoformat(value.strip())
    except ValueError:
        return None


def get_duration(row):
    """Use duration_seconds, or calculate duration from start and end."""
    value = row.get("duration_seconds", "").strip()

    if value:
        try:
            return max(0.0, float(value))
        except ValueError:
            pass

    start = parse_time(row.get("start_time", ""))
    end = parse_time(row.get("end_time", ""))

    if start and end:
        return max(0.0, (end - start).total_seconds())

    return 0.0


def main():
    csv_path = input("Paste the full path to a conversation CSV: ").strip()
    csv_path = Path(csv_path.strip('"'))

    if not csv_path.exists():
        print(f"\nFile not found: {csv_path}")
        return

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        print("The CSV has no data rows.")
        return

    required_columns = {"speaker_type"}
    available_columns = set(rows[0].keys())

    if not required_columns.issubset(available_columns):
        print("This CSV needs a 'speaker_type' column.")
        print("Columns found:", ", ".join(available_columns))
        return

    # Keep rows labelled as Human or Robot.
    turns = []
    for row in rows:
        speaker_type = (row.get("speaker_type") or "").strip().lower()

        if speaker_type in {"human", "robot"}:
            row["_speaker_type"] = speaker_type
            row["_duration"] = get_duration(row)
            row["_speaker_id"] = (row.get("speaker_id") or "").strip()
            turns.append(row)

    if not turns:
        print("No rows labelled Human or Robot were found.")
        return

    human_turns = [row for row in turns if row["_speaker_type"] == "human"]
    robot_turns = [row for row in turns if row["_speaker_type"] == "robot"]

    total_turns = len(turns)
    total_speaking_time = sum(row["_duration"] for row in turns)
    human_speaking_time = sum(row["_duration"] for row in human_turns)
    robot_speaking_time = sum(row["_duration"] for row in robot_turns)

    print("\n--- Conversation summary ---")
    print(f"Turns analysed: {total_turns}")
    print(f"Human turns: {len(human_turns)}")
    print(f"Robot turns: {len(robot_turns)}")

    if total_turns:
        print(f"Robot share of turns: {len(robot_turns) / total_turns:.1%}")

    print(f"Human speaking time: {human_speaking_time:.1f} seconds")
    print(f"Robot speaking time: {robot_speaking_time:.1f} seconds")

    if total_speaking_time:
        print(
            "Robot share of speaking time: "
            f"{robot_speaking_time / total_speaking_time:.1%}"
        )

    # Sum human speaking time by speaker ID.
    human_time_by_id = {}
    missing_human_id = False

    for row in human_turns:
        speaker_id = row["_speaker_id"]

        if not speaker_id or speaker_id.lower() in {"null", "none", "unknown"}:
            missing_human_id = True
            speaker_id = "ID unavailable"

        human_time_by_id[speaker_id] = (
            human_time_by_id.get(speaker_id, 0.0) + row["_duration"]
        )

    print("\nHuman speaking time by ID:")
    for speaker_id, seconds in sorted(human_time_by_id.items()):
        print(f"  {speaker_id}: {seconds:.1f} seconds")

    # Calculate normalised Shannon entropy only when all three student IDs exist.
    unique_ids = {
        row["_speaker_id"]
        for row in human_turns
        if row["_speaker_id"]
        and row["_speaker_id"].lower() not in {"null", "none", "unknown"}
    }

    if not missing_human_id and len(unique_ids) == 3 and human_speaking_time > 0:
        shares = [
            human_time_by_id[speaker_id] / human_speaking_time
            for speaker_id in unique_ids
        ]
        entropy = -sum(p * math.log(p) for p in shares if p > 0) / math.log(3)
        print(f"\nNormalised speaking-time equality (0–1): {entropy:.3f}")
    else:
        print(
            "\nSpeaking-time equality not calculated: "
            "the CSV needs reliable IDs for all three students."
        )

    # Count consecutive turn transitions.
    human_to_human = 0
    human_to_robot = 0
    robot_to_human = 0
    robot_to_robot = 0

    for previous, current in zip(turns, turns[1:]):
        pair = (previous["_speaker_type"], current["_speaker_type"])

        if pair == ("human", "human"):
            human_to_human += 1
        elif pair == ("human", "robot"):
            human_to_robot += 1
        elif pair == ("robot", "human"):
            robot_to_human += 1
        else:
            robot_to_robot += 1

    print("\nTurn transitions:")
    print(f"  Human → Human: {human_to_human}")
    print(f"  Human → Robot: {human_to_robot}")
    print(f"  Robot → Human: {robot_to_human}")
    print(f"  Robot → Robot: {robot_to_robot}")

    # Estimate robot response latency from the preceding human turn.
    latencies = []

    for index, row in enumerate(turns):
        if row["_speaker_type"] != "robot":
            continue

        robot_start = parse_time(row.get("start_time", ""))
        if not robot_start:
            continue

        previous_human = next(
            (
                turns[i]
                for i in range(index - 1, -1, -1)
                if turns[i]["_speaker_type"] == "human"
            ),
            None,
        )

        if previous_human:
            human_end = parse_time(previous_human.get("end_time", ""))
            if human_end:
                latencies.append((robot_start - human_end).total_seconds())

    if latencies:
        average_latency = sum(latencies) / len(latencies)
        overlaps = sum(value < 0 for value in latencies)
        print(f"\nAverage robot response latency: {average_latency:.2f} seconds")
        print(f"Robot starts overlapping the preceding human turn: {overlaps} times")
    else:
        print(
            "\nResponse latency not calculated: "
            "usable start_time and end_time values are needed."
        )


if __name__ == "__main__":
    main()