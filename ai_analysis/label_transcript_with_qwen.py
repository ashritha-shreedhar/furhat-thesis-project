"""
Add an exploratory Sprint Retrospective topic label to each human turn.

Labels:
    went_well
    went_poorly
    improvement
    other

Input:  a Furhat conversation CSV or MediaPipe-joined conversation CSV
Output: a copy of the input CSV with a qwen3_retro_theme column

The model's labels need human review before they are used as research results.
"""

import csv
import json
import urllib.error
import urllib.request
from pathlib import Path


MODEL = "qwen3:4b"
OLLAMA_URL = "http://localhost:11434/api/chat"
OUTPUT_FOLDER = Path(__file__).parent / "results"

LABELS = {"went_well", "went_poorly", "improvement", "other"}
OUTPUT_COLUMN = "qwen3_retro_theme"

SYSTEM_PROMPT = """
You classify student contributions from a Sprint Retrospective discussion.

Choose exactly one topic label for the current HUMAN contribution:

- went_well: describes something positive that worked or went well
- went_poorly: describes a problem, difficulty, or something that did not go well
- improvement: proposes a change or action to make things better
- other: unrelated to the retrospective, a greeting, a simple acknowledgement,
  a robot-directed test, or too unclear to assign to one of the first three

Use the preceding conversation only to understand the current contribution.
Classify what the student actually says; do not infer missing details.
If a contribution clearly contains more than one topic, choose its main topic.
When uncertain, choose other.

Return only valid JSON in this exact format:
{"theme": "one_label"}
"""


def ask_qwen(current_text, context_text):
    """Ask the local Qwen3 model to label one human contribution."""
    prompt = (
        f"Recent conversation for context:\n{context_text or '[No earlier turns]'}\n\n"
        f"Current human contribution to classify:\n{current_text}"
    )

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "format": "json",
        "think": False,
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0},
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))

    answer = json.loads(result["message"]["content"])
    theme = str(answer.get("theme", "")).strip().lower()

    if theme not in LABELS:
        raise ValueError(f"Unexpected theme from model: {theme!r}")

    return theme


def main():
    raw_path = input("Paste the full path to the conversation CSV: ").strip()
    input_path = Path(raw_path.strip('"')).expanduser()

    if not input_path.is_file():
        print(f"File not found: {input_path}")
        return

    with input_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            print("The CSV has no header row.")
            return

        rows = list(reader)
        columns = list(reader.fieldnames)

    required = {"speaker_type", "transcript"}
    missing = required - set(columns)
    if missing:
        print("CSV is missing required columns:", ", ".join(sorted(missing)))
        return

    if OUTPUT_COLUMN not in columns:
        columns.append(OUTPUT_COLUMN)

    human_indices = [
        index
        for index, row in enumerate(rows)
        if row.get("speaker_type", "").strip().lower() == "human"
        and row.get("transcript", "").strip()
    ]

    if not human_indices:
        print("No non-empty Human transcript rows were found.")
        return

    print(f"Labelling {len(human_indices)} human turns with {MODEL}...")

    failures = 0

    for count, row_index in enumerate(human_indices, start=1):
        row = rows[row_index]

        # Give the model up to four preceding turns for context.
        earlier_rows = rows[max(0, row_index - 4):row_index]
        context_lines = []

        for earlier in earlier_rows:
            text = earlier.get("transcript", "").strip()
            if text:
                speaker = earlier.get("speaker_type", "Unknown").strip()
                context_lines.append(f"{speaker}: {text}")

        context_text = "\n".join(context_lines)

        try:
            row[OUTPUT_COLUMN] = ask_qwen(
                row["transcript"].strip(),
                context_text,
            )
            print(f"{count}/{len(human_indices)}: {row[OUTPUT_COLUMN]}")

        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            ValueError,
            KeyError,
            json.JSONDecodeError,
        ) as error:
            row[OUTPUT_COLUMN] = "ERROR"
            failures += 1
            print(f"{count}/{len(human_indices)}: failed ({error})")

    # Leave robot turns and empty turns without a topic label.
    for row in rows:
        row.setdefault(OUTPUT_COLUMN, "")

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_FOLDER / f"{input_path.stem}_qwen3_topics.csv"

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nFinished. Output saved to:\n{output_path}")

    if failures:
        print(f"{failures} turn(s) could not be labelled and are marked ERROR.")


if __name__ == "__main__":
    main()