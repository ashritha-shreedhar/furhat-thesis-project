"""Summarise provisional possible-overlap flags from either MediaPipe CSV.

This script counts each frame/sample once, even though the CSV may have one
row per visible person. It reports candidate flags, not confirmed speech.
"""

import csv
from collections import Counter
from itertools import combinations
from pathlib import Path


def as_bool(value):
    """Convert common CSV representations of true/false into a Boolean."""
    return str(value).strip().lower() in {"true", "1", "yes"}


def parse_ids(value):
    """Read pipe-separated IDs such as '0|1' or 'P1|P2'."""
    return {
        item.strip()
        for item in (value or "").split("|")
        if item.strip()
    }


def main():
    csv_path = Path(
        input("Paste the path to a new MediaPipe CSV: ").strip()
    ).expanduser()

    if not csv_path.is_file():
        print(f"File not found: {csv_path}")
        return

    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        columns = reader.fieldnames or []

    # The two scripts use different column names for their candidate IDs.
    if "candidate_user_ids" in columns:
        candidates_column = "candidate_user_ids"
        id_type = "Furhat user"
    elif "candidate_local_person_ids" in columns:
        candidates_column = "candidate_local_person_ids"
        id_type = "temporary laptop-camera person"
    else:
        print("This CSV does not have a column containing all candidate IDs.")
        print("Run the updated MediaPipe script to create a new CSV first.")
        return

    required = {"elapsed_seconds", "mic_active", "possible_overlap"}
    missing = required - set(columns)

    if missing:
        print("This CSV is missing required overlap-analysis columns:")
        print(", ".join(sorted(missing)))
        print("Run the updated MediaPipe script to create a new CSV first.")
        return

    # Furhat-feed CSVs identify camera frames; laptop CSVs identify samples.
    if "frame_number" in columns:
        sample_column = "frame_number"
    elif "sample_number" in columns:
        sample_column = "sample_number"
    else:
        print("Could not find frame_number or sample_number in this CSV.")
        return

    # Combine rows for the same frame/sample into one record.
    samples = {}

    for row in rows:
        sample_id = (row.get(sample_column) or "").strip()
        if not sample_id:
            continue

        sample = samples.setdefault(
            sample_id,
            {
                "elapsed": None,
                "mic_active": False,
                "possible_overlap": False,
                "candidate_ids": set(),
            },
        )

        try:
            sample["elapsed"] = float(row["elapsed_seconds"])
        except (TypeError, ValueError):
            pass

        sample["mic_active"] |= as_bool(row["mic_active"])
        sample["possible_overlap"] |= as_bool(row["possible_overlap"])
        sample["candidate_ids"].update(parse_ids(row[candidates_column]))

    ordered_samples = sorted(
        samples.values(),
        key=lambda sample: (
            sample["elapsed"] is None,
            sample["elapsed"] if sample["elapsed"] is not None else 0.0,
        ),
    )

    if not ordered_samples:
        print("No usable frame/sample records were found.")
        return

    elapsed_values = sorted(
        {
            sample["elapsed"]
            for sample in ordered_samples
            if sample["elapsed"] is not None
        }
    )

    intervals = [
        later - earlier
        for earlier, later in zip(elapsed_values, elapsed_values[1:])
        if later > earlier
    ]

    if intervals:
        frame_seconds = sorted(intervals)[len(intervals) // 2]
    else:
        frame_seconds = 0.0

    total_samples = len(ordered_samples)
    mic_samples = sum(sample["mic_active"] for sample in ordered_samples)
    samples_with_candidates = sum(
        bool(sample["candidate_ids"]) for sample in ordered_samples
    )
    overlap_samples = sum(
        sample["possible_overlap"] for sample in ordered_samples
    )

    total_duration = (
        elapsed_values[-1] - elapsed_values[0] + frame_seconds
        if elapsed_values
        else 0.0
    )
    estimated_overlap_duration = overlap_samples * frame_seconds

    candidate_sample_counts = Counter()
    pair_sample_counts = Counter()

    for sample in ordered_samples:
        candidate_ids = sorted(sample["candidate_ids"])

        for person_id in candidate_ids:
            candidate_sample_counts[person_id] += 1

        if sample["possible_overlap"]:
            for pair in combinations(candidate_ids, 2):
                pair_sample_counts[pair] += 1

    print("\n--- Provisional overlap summary ---")
    print(f"File: {csv_path}")
    print(f"ID type: {id_type}")
    print(f"Frames/samples analysed: {total_samples}")
    print(f"Estimated duration: {total_duration:.1f} seconds")
    print(f"Samples with microphone activity: {mic_samples}")
    print(f"Samples with at least one candidate: {samples_with_candidates}")
    print(f"Possible-overlap samples: {overlap_samples}")
    print(
        "Estimated time flagged as possible overlap: "
        f"{estimated_overlap_duration:.1f} seconds"
    )

    if mic_samples:
        percentage = overlap_samples / mic_samples * 100
        print(
            "Possible-overlap samples among mic-active samples: "
            f"{percentage:.1f}%"
        )

    print("\nCandidate samples by ID:")
    if candidate_sample_counts:
        for person_id, count in sorted(candidate_sample_counts.items()):
            print(f"  {person_id}: {count}")
    else:
        print("  No candidate IDs recorded.")

    print("\nCandidate pairs in possible-overlap samples:")
    if pair_sample_counts:
        for pair, count in sorted(pair_sample_counts.items()):
            print(f"  {pair[0]} and {pair[1]}: {count} samples")
    else:
        print("  No candidate pairs were flagged.")

    print(
        "\nThese are provisional mouth-motion and microphone flags. "
        "Check flagged times against synchronized video/audio before "
        "treating them as overlapping speech."
    )


if __name__ == "__main__":
    main()