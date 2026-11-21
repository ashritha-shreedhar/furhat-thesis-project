"""
Summarise raw MediaPipe CSV files created from Furhat camera/audio feeds.

This reports descriptive information for each recording:
- duration and approximate frame rate
- visible Furhat user IDs
- microphone activity and RMS
- mouth opening and movement readings
- frequency of candidate speaker-ID assignments

Candidate coverage is not speaker-ID accuracy. Accuracy requires checking
the assigned IDs against manually labelled video.
"""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean


DATA_FOLDER = Path("mediapipe_data")
OUTPUT_FOLDER = Path("analysis_folder")
OUTPUT_FILE = OUTPUT_FOLDER / "mediapipe_file_summary.csv"


def number(value):
    """Convert a CSV cell to a finite float, or return None if unusable."""
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def is_true(value):
    """Interpret common true values from a CSV cell."""
    return str(value).strip().lower() in {"true", "1", "yes"}


def empty_summary(path):
    """Return a complete summary row for a CSV with no data rows."""
    return {
        "file": str(path),
        "status": "empty file",
        "frame_count": 0,
        "duration_seconds": "",
        "approximate_fps": "",
        "visible_furhat_user_ids": "",
        "mean_visible_user_count": "",
        "max_visible_user_count": "",
        "mic_active_frames": "",
        "mic_active_percent": "",
        "mean_mic_rms": "",
        "max_mic_rms": "",
        "candidate_frames": "",
        "candidate_frame_percent": "",
        "candidate_id_frame_counts": "",
        "mean_mouth_opening_ratio": "",
        "mean_mouth_motion_per_second": "",
    }


def analyse_file(path):
    """Return one diagnostic summary row for a raw MediaPipe CSV."""
    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)

    if not rows:
        return empty_summary(path)

    # Parse elapsed times to estimate recording duration and frame rate.
    elapsed = [
        number(row.get("elapsed_seconds"))
        for row in rows
    ]
    elapsed = [value for value in elapsed if value is not None]

    # Parse microphone volume readings.
    mic_rms = [
        number(row.get("mic_rms"))
        for row in rows
    ]
    mic_rms = [value for value in mic_rms if value is not None]

    # Parse mouth measurements. These may be blank when no face is detected.
    mouth_opening = [
        number(row.get("mouth_opening_ratio"))
        for row in rows
    ]
    mouth_opening = [value for value in mouth_opening if value is not None]

    mouth_motion = [
        number(row.get("mouth_motion_per_second"))
        for row in rows
    ]
    mouth_motion = [value for value in mouth_motion if value is not None]

    # Count the frames where the microphone was marked active.
    mic_active_frames = sum(
        is_true(row.get("mic_active", ""))
        for row in rows
    )

    # Count how many frames were assigned to each candidate speaker ID.
    candidate_ids = [
        row.get("candidate_user_id", "").strip()
        for row in rows
        if row.get("candidate_user_id", "").strip()
    ]
    candidate_counts = Counter(candidate_ids)

    # Furhat user IDs reported as visible by the camera feed.
    visible_ids = sorted({
        row.get("furhat_user_id", "").strip()
        for row in rows
        if row.get("furhat_user_id", "").strip()
    })

    visible_counts = [
        number(row.get("visible_user_count"))
        for row in rows
    ]
    visible_counts = [value for value in visible_counts if value is not None]

    # Estimate duration and frames per second from elapsed_seconds.
    duration_seconds = None
    approximate_fps = None

    if elapsed:
        duration_seconds = max(elapsed) - min(elapsed)

        if duration_seconds > 0 and len(rows) > 1:
            approximate_fps = (len(rows) - 1) / duration_seconds

    # Store candidate counts in one readable CSV cell.
    candidate_distribution = "; ".join(
        f"{candidate_id}: {count}"
        for candidate_id, count in sorted(candidate_counts.items())
    )

    return {
        "file": str(path),
        "status": "ok",
        "frame_count": len(rows),
        "duration_seconds": (
            round(duration_seconds, 2)
            if duration_seconds is not None else ""
        ),
        "approximate_fps": (
            round(approximate_fps, 2)
            if approximate_fps is not None else ""
        ),
        "visible_furhat_user_ids": ", ".join(visible_ids),
        "mean_visible_user_count": (
            round(mean(visible_counts), 2)
            if visible_counts else ""
        ),
        "max_visible_user_count": (
            max(visible_counts)
            if visible_counts else ""
        ),
        "mic_active_frames": mic_active_frames,
        "mic_active_percent": round(
            100 * mic_active_frames / len(rows), 2
        ),
        "mean_mic_rms": (
            round(mean(mic_rms), 2)
            if mic_rms else ""
        ),
        "max_mic_rms": (
            round(max(mic_rms), 2)
            if mic_rms else ""
        ),
        "candidate_frames": len(candidate_ids),
        "candidate_frame_percent": round(
            100 * len(candidate_ids) / len(rows), 2
        ),
        "candidate_id_frame_counts": candidate_distribution,
        "mean_mouth_opening_ratio": (
            round(mean(mouth_opening), 4)
            if mouth_opening else ""
        ),
        "mean_mouth_motion_per_second": (
            round(mean(mouth_motion), 4)
            if mouth_motion else ""
        ),
    }


def main():
    # Select raw Furhat-feed files. This pattern excludes files named
    # laptop_camera_mouth_activity_*.csv.
    files = sorted(DATA_FOLDER.glob("mouth_activity_*.csv"))

    if not files:
        print(f"No raw Furhat-feed CSV files found in: {DATA_FOLDER}")
        return

    summaries = [analyse_file(path) for path in files]

    # Collect every output key from every file summary. This handles empty
    # files even when they have fewer fields than non-empty files.
    columns = []
    for summary in summaries:
        for key in summary:
            if key not in columns:
                columns.append(key)

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    # Write one row per recording for review in Excel.
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summaries)

    print(f"MediaPipe files summarised: {len(summaries)}")
    print(f"Summary saved to: {OUTPUT_FILE}")
    print("\nPer-file overview:")

    for summary in summaries:
        print(
            f"- {Path(summary['file']).name}: "
            f"{summary['frame_count']} frames, "
            f"{summary['duration_seconds']} seconds, "
            f"{summary['candidate_frame_percent']}% candidate frames, "
            f"IDs [{summary['candidate_id_frame_counts']}]"
        )


if __name__ == "__main__":
    main()