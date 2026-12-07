"""Plot exploratory measures for each joined session.

Reads analysis_folder/analysis_results/session_metrics.csv
Saves analysis_folder/analysis_results/session_metric_plots.png
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ANALYSIS_FOLDER = Path(__file__).resolve().parent
RESULTS_FOLDER = ANALYSIS_FOLDER / "analysis_results"
INPUT_FILE = RESULTS_FOLDER / "session_metrics.csv"
OUTPUT_FILE = RESULTS_FOLDER / "session_metric_plots.png"


def main():
    if not INPUT_FILE.is_file():
        print(f"Session metrics not found:\n{INPUT_FILE}")
        print('Run: python "analysis_folder/run_full_analysis.py"')
        return

    with INPUT_FILE.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        print("The session metrics file has no rows.")
        return

    plots = [
        ("robot_turn_share", "Robot share of turns", "Share (%)", True),
        (
            "robot_speaking_time_share",
            "Robot share of speaking time",
            "Share (%)",
            True,
        ),
        (
            "human_speaking_seconds",
            "Human speaking time",
            "Seconds",
            False,
        ),
        (
            "mean_robot_response_latency_seconds",
            "Mean robot response latency",
            "Seconds",
            False,
        ),
    ]

    colors = {
        "extrovert": "#3B82F6",
        "introvert": "#F59E0B",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes = axes.flatten()

    for ax, (column, title, ylabel, as_percent) in zip(axes, plots):
        valid_rows = []

        for row in rows:
            try:
                value = float(row.get(column, ""))
            except (TypeError, ValueError):
                continue

            if as_percent:
                value *= 100

            condition = (row.get("condition") or "unknown").lower()
            filename = row.get("session_file", "session")
            short_name = filename.replace("_mediapipe_joined.csv", "")
            valid_rows.append((short_name, condition, value))

        if not valid_rows:
            ax.set_title(f"{title}\n(no data available)")
            ax.set_axis_off()
            continue

        labels = [item[0] for item in valid_rows]
        values = [item[2] for item in valid_rows]
        bar_colors = [
            colors.get(item[1], "#9CA3AF") for item in valid_rows
        ]

        positions = list(range(len(valid_rows)))
        ax.bar(positions, values, color=bar_colors)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.25)

        for position, value in zip(positions, values):
            ax.text(position, value, f"{value:.2f}", ha="center", va="bottom")

    fig.suptitle(
        "Exploratory session measures\n"
        "Each bar is one session; these are not statistical comparisons",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_FILE, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Plot saved to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    main()