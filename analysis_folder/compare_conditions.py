"""Compare introvert and extrovert sessions descriptively.

Reads:
    analysis_folder/analysis_results/session_metrics.csv
    analysis_folder/analysis_results/transition_counts.csv

Creates:
    analysis_folder/session_metadata_template.csv
    analysis_folder/analysis_results/condition_comparison.csv
    analysis_folder/analysis_results/paired_group_differences.csv
    analysis_folder/analysis_results/paired_metric_summary.csv

For paired group comparisons, fill in group_id in
analysis_folder/session_metadata.csv.

No significance tests are performed. Candidate speaker IDs and any
speaker-equality measures remain provisional until manually checked.
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path


ANALYSIS_FOLDER = Path(__file__).resolve().parent
RESULTS_FOLDER = ANALYSIS_FOLDER / "analysis_results"
SESSION_METRICS_FILE = RESULTS_FOLDER / "session_metrics.csv"
TRANSITIONS_FILE = RESULTS_FOLDER / "transition_counts.csv"
METADATA_FILE = ANALYSIS_FOLDER / "session_metadata.csv"
METADATA_TEMPLATE = ANALYSIS_FOLDER / "session_metadata_template.csv"

METRICS_TO_COMPARE = [
    "robot_turn_share",
    "human_speaking_seconds",
    "robot_speaking_seconds",
    "robot_speaking_time_share",
    "mean_robot_response_latency_seconds",
    "verified_human_time_entropy",
    "verified_human_turn_entropy",
    "human_to_human_transitions",
    "human_to_robot_transitions",
    "robot_to_human_transitions",
]


def read_csv(path):
    """Read a CSV file and return its rows as dictionaries."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, columns=None):
    """Write rows to CSV, including the requested columns."""
    if rows:
        columns = list(rows[0].keys())
    elif columns is None:
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def as_number(value):
    """Convert a CSV value to a number, or return None if blank/invalid."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def ensure_metadata_template(session_rows):
    """Create a blank metadata template without overwriting user edits."""
    if METADATA_TEMPLATE.exists():
        return

    with METADATA_TEMPLATE.open("w", newline="", encoding="utf-8") as file:
        columns = ["session_file", "group_id", "condition", "order"]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for row in session_rows:
            writer.writerow({
                "session_file": row.get("session_file", ""),
                "group_id": "",
                "condition": row.get("condition", ""),
                "order": "",
            })


def load_metadata():
    """Read group metadata if the user has created the filled metadata file."""
    metadata = {}

    if not METADATA_FILE.exists():
        return metadata

    for row in read_csv(METADATA_FILE):
        filename = (row.get("session_file") or "").strip()
        if filename:
            metadata[filename] = {
                "group_id": (row.get("group_id") or "").strip(),
                "condition": (row.get("condition") or "").strip().lower(),
                "order": (row.get("order") or "").strip(),
            }

    return metadata


def transition_type(speaker_id):
    """Classify a transition endpoint as human, robot, or unknown."""
    speaker_id = (speaker_id or "").strip()

    if speaker_id == "Furhat":
        return "robot"
    if speaker_id in {"", "Unknown"}:
        return "unknown"
    return "human"


def add_transition_measures(session_rows):
    """Add broad human/robot transition counts from transition_counts.csv."""
    counts = defaultdict(CounterLike)

    if not TRANSITIONS_FILE.exists():
        return session_rows

    for row in read_csv(TRANSITIONS_FILE):
        filename = (row.get("session_file") or "").strip()
        pair = (row.get("transition") or "").split("->")

        if len(pair) != 2:
            continue

        previous_type = transition_type(pair[0])
        current_type = transition_type(pair[1])
        count = int(as_number(row.get("count")) or 0)

        if previous_type == "unknown" or current_type == "unknown":
            continue

        key = f"{previous_type}_to_{current_type}"
        counts[filename][key] += count

    for row in session_rows:
        filename = row.get("session_file", "")
        for key in (
            "human_to_human",
            "human_to_robot",
            "robot_to_human",
            "robot_to_robot",
        ):
            row[f"{key}_transitions"] = counts[filename][key]

    return session_rows


class CounterLike(defaultdict):
    """A small integer counter stored by session filename."""

    def __init__(self):
        super().__init__(int)


def make_condition_comparison(session_rows):
    """Calculate session counts, means and medians by condition."""
    grouped = defaultdict(list)

    for row in session_rows:
        condition = (row.get("condition") or "unknown").lower()
        grouped[condition].append(row)

    output = []

    for condition, rows in sorted(grouped.items()):
        result = {
            "condition": condition,
            "session_count": len(rows),
        }

        for metric in METRICS_TO_COMPARE:
            values = [
                value for row in rows
                if (value := as_number(row.get(metric))) is not None
            ]
            result[f"{metric}_n"] = len(values)
            result[f"{metric}_mean"] = (
                round(statistics.mean(values), 4) if values else ""
            )
            result[f"{metric}_median"] = (
                round(statistics.median(values), 4) if values else ""
            )

        output.append(result)

    return output


def make_paired_differences(session_rows, metadata):
    """Calculate extrovert-minus-introvert differences for matched groups."""
    by_group_condition = defaultdict(list)

    for row in session_rows:
        filename = row.get("session_file", "")
        details = metadata.get(filename, {})
        group_id = details.get("group_id", "")
        condition = (
            details.get("condition")
            or row.get("condition")
            or ""
        ).lower()

        if group_id and condition in {"introvert", "extrovert"}:
            by_group_condition[(group_id, condition)].append(row)

    group_ids = sorted({group for group, _ in by_group_condition})
    pair_rows = []
    summary_rows = []

    for metric in METRICS_TO_COMPARE:
        differences = []

        for group_id in group_ids:
            introvert_rows = by_group_condition.get(
                (group_id, "introvert"), []
            )
            extrovert_rows = by_group_condition.get(
                (group_id, "extrovert"), []
            )

            if not introvert_rows or not extrovert_rows:
                continue

            intro_values = [
                value for row in introvert_rows
                if (value := as_number(row.get(metric))) is not None
            ]
            extro_values = [
                value for row in extrovert_rows
                if (value := as_number(row.get(metric))) is not None
            ]

            if not intro_values or not extro_values:
                continue

            intro_mean = statistics.mean(intro_values)
            extro_mean = statistics.mean(extro_values)
            difference = extro_mean - intro_mean
            differences.append(difference)

            pair_rows.append({
                "group_id": group_id,
                "metric": metric,
                "introvert_value": round(intro_mean, 4),
                "extrovert_value": round(extro_mean, 4),
                "difference_extrovert_minus_introvert": round(difference, 4),
            })

        summary_rows.append({
            "metric": metric,
            "paired_group_count": len(differences),
            "mean_paired_difference": (
                round(statistics.mean(differences), 4)
                if differences else ""
            ),
            "median_paired_difference": (
                round(statistics.median(differences), 4)
                if differences else ""
            ),
            "interpretation": (
                "descriptive only; no significance test"
                if differences else "no complete paired group data"
            ),
        })

    return pair_rows, summary_rows


def main():
    if not SESSION_METRICS_FILE.is_file():
        print(f"Session metrics not found:\n{SESSION_METRICS_FILE}")
        print('Run: python "analysis_folder/run_full_analysis.py"')
        return

    session_rows = read_csv(SESSION_METRICS_FILE)

    if not session_rows:
        print("The session metrics file has no rows.")
        return

    ensure_metadata_template(session_rows)
    metadata = load_metadata()
    session_rows = add_transition_measures(session_rows)

    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

    condition_rows = make_condition_comparison(session_rows)
    paired_rows, paired_summary = make_paired_differences(
        session_rows,
        metadata,
    )

    write_csv(
        RESULTS_FOLDER / "condition_comparison.csv",
        condition_rows,
    )
    write_csv(
        RESULTS_FOLDER / "paired_group_differences.csv",
        paired_rows,
        columns=[
            "group_id",
            "metric",
            "introvert_value",
            "extrovert_value",
            "difference_extrovert_minus_introvert",
        ],
    )
    write_csv(
        RESULTS_FOLDER / "paired_metric_summary.csv",
        paired_summary,
    )

    print(f"Sessions compared: {len(session_rows)}")
    print(f"Outputs saved in:\n{RESULTS_FOLDER}")
    print(f"Group metadata template:\n{METADATA_TEMPLATE}")

    if not METADATA_FILE.exists():
        print(
            "\nCondition summaries are ready. To calculate within-group "
            "differences later, fill the template's group_id column and save "
            "it as session_metadata.csv."
        )
    else:
        complete_pairs = sum(
            1 for row in paired_summary
            if row["paired_group_count"] > 0
        )
        print(
            f"\nPaired comparisons with data: {complete_pairs} metric(s). "
            "These are descriptive differences, not significance tests."
        )


if __name__ == "__main__":
    main()