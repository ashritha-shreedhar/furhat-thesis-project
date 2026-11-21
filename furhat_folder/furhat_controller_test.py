"""
Furhat thesis conversation runtime.

Flow:
1. Furhat listens and records recognized human speech.
2. A speech-end event starts a short floor check. New speech resets it.
3. Obvious unfinished transcript endings receive a little extra time.
4. A clear request naming Anna can override the normal controller rules.
5. Otherwise, the existing controller decides whether Anna contributes.
6. The LLM generates words only after the controller approves speaking.

The controller.py file is not changed by this script.
"""

import asyncio
import csv
import re
import sys
from datetime import datetime
from pathlib import Path

from furhat_realtime_api import AsyncFurhatClient, Events

from llm_response import (
    choose_response_style,
    generate_response,
)


# ============================================================
# Import the existing controller
# ============================================================

CONTROLLER_FOLDER = (
    Path(__file__).resolve().parent.parent
    / "controller_folder"
)
sys.path.insert(0, str(CONTROLLER_FOLDER))

from controller import TurnTakingController


# ============================================================
# Session settings
# ============================================================

PERSONA = "introvert"       # Set to "extrovert" for that condition.
FURHAT_HOST = "localhost"   # Use the robot IP for the physical robot.

# Furhat waits for this much silence before reporting speech end.
# This protects ordinary 1–2 second thinking pauses.
END_SPEECH_TIMEOUT = 2.5

# Additional floor check after Furhat reports speech end.
# A new speech onset resets this timer.
FLOOR_CLEAR_SECONDS = 1.0

# Extra patience for a transcript ending in an obviously unfinished phrase.
INCOMPLETE_EXTRA_WAIT = 1.5

ROBOT_SPEECH_TIMEOUT = 45.0


# ============================================================
# Helpers
# ============================================================

def timestamp_now():
    """Return local time with timezone and milliseconds."""

    return datetime.now().astimezone().isoformat(
        timespec="milliseconds"
    )


def has_anna_name(text):
    """Recognize Anna and a common speech-recognition variant, Ana."""

    return bool(
        re.search(r"\b(?:anna|ana)\b", text or "", re.IGNORECASE)
    )


def transcript_looks_incomplete(text):
    """
    Catch a few obvious unfinished endings.

    Furhat ASR often omits punctuation. This check is a safety heuristic,
    not a perfect sentence-completion model.
    """

    words = re.findall(r"[a-z']+", (text or "").lower())

    if len(words) < 3:
        return True

    unfinished_last_words = {
        "a", "an", "the",
        "and", "but", "because", "so",
        "if", "when", "while",
        "to", "for", "of", "with", "about",
        "that", "which", "who",
        "is", "are", "was", "were",
        "can", "could", "would", "should", "will",
        "do", "does", "did",
        "have", "has", "had",
    }

    if words[-1] in unfinished_last_words:
        return True

    last_two_words = " ".join(words[-2:])
    unfinished_phrases = {
        "i think",
        "we think",
        "i would",
        "we would",
        "i want",
        "we want",
        "there is",
        "there are",
    }

    return last_two_words in unfinished_phrases


def combine_segments(segments):
    """Join recognized segments since the last controller decision."""

    return " ".join(
        segment["text"].strip()
        for segment in segments
        if segment.get("text", "").strip()
    ).strip()


# ============================================================
# Main program
# ============================================================

async def main():
    persona = PERSONA.lower().strip()

    if persona not in {"introvert", "extrovert"}:
        raise ValueError(
            "PERSONA must be 'introvert' or 'extrovert'."
        )

    # Keep using the existing controller and its current parameters.
    controller = TurnTakingController(persona)

    print("\n========================================")
    print(f"Starting {persona.upper()} Anna")
    print("========================================")
    print(f"Furhat host: {FURHAT_HOST}")
    print(f"Speech-end timeout: {END_SPEECH_TIMEOUT:.1f}s")
    print(f"Additional floor check: {FLOOR_CLEAR_SECONDS:.1f}s")
    print(f"Extra wait for unfinished text: {INCOMPLETE_EXTRA_WAIT:.1f}s")
    print("Named requests and controller-approved contributions are enabled.")
    print("The LLM does not decide when Anna speaks.")

    # Keep the existing experiment_data folder and CSV-style structure.
    project_folder = Path(__file__).resolve().parent.parent
    data_folder = project_folder / "experiment_data"
    data_folder.mkdir(parents=True, exist_ok=True)

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = data_folder / f"{persona}_session_{session_id}.csv"

    columns = [
        "turn_number",
        "start_time",
        "end_time",
        "duration_seconds",
        "speaker_type",
        "speaker_id",
        "transcript",
        "language",
        "condition",
    ]

    csv_output = csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    )
    csv_writer = csv.DictWriter(
        csv_output,
        fieldnames=columns,
    )
    csv_writer.writeheader()
    csv_output.flush()

    print(f"\nConversation data will be saved to:\n{csv_path}")

    turn_number = 0
    human_speech_start = None
    robot_speech_start = None
    robot_speech_end_received = False

    pending_segments = []
    conversation_history = []

    speech_revision = 0
    floor_clear_event = asyncio.Event()
    floor_check_task = None
    incomplete_wait_expired = False
    speech_finished_event = asyncio.Event()

    furhat = AsyncFurhatClient(host=FURHAT_HOST)
    furhat.set_logging_level("INFO")

    def save_turn(
        start_time,
        end_time,
        speaker_type,
        speaker_id,
        transcript,
        language="",
    ):
        """Write a human or robot speech segment to the session CSV."""

        nonlocal turn_number

        if not start_time:
            start_time = end_time

        try:
            duration = (
                datetime.fromisoformat(end_time)
                - datetime.fromisoformat(start_time)
            ).total_seconds()
        except (TypeError, ValueError):
            duration = 0.0

        turn_number += 1

        csv_writer.writerow({
            "turn_number": turn_number,
            "start_time": start_time,
            "end_time": end_time,
            "duration_seconds": round(max(duration, 0.0), 3),
            "speaker_type": speaker_type,
            "speaker_id": speaker_id,
            "transcript": transcript,
            "language": language,
            "condition": persona,
        })
        csv_output.flush()
        print(f"Saved {speaker_type} turn {turn_number}.")

    async def mark_floor_clear(revision):
        """
        Wait for a quiet interval, extending it for an unfinished phrase.

        If another person starts speaking, the event handler cancels this
        task and starts a new check after that speech segment ends.
        """

        nonlocal incomplete_wait_expired

        try:
            await asyncio.sleep(FLOOR_CLEAR_SECONDS)

            current_text = combine_segments(pending_segments)

            if transcript_looks_incomplete(current_text):
                print(
                    "\nThe recognized text appears unfinished. "
                    f"Waiting another {INCOMPLETE_EXTRA_WAIT:.1f}s."
                )
                await asyncio.sleep(INCOMPLETE_EXTRA_WAIT)

                if revision == speech_revision:
                    incomplete_wait_expired = True

        except asyncio.CancelledError:
            return

        if (
            revision == speech_revision
            and not controller.human_is_speaking
            and not controller.robot_is_speaking
        ):
            floor_clear_event.set()
            print("\nFloor check completed.")

    async def on_student_speech_start(event):
        """Reset the floor timer whenever a person starts speaking."""

        nonlocal human_speech_start
        nonlocal floor_check_task
        nonlocal speech_revision
        nonlocal incomplete_wait_expired

        if controller.robot_is_speaking:
            return

        speech_revision += 1
        incomplete_wait_expired = False
        floor_clear_event.clear()

        if floor_check_task and not floor_check_task.done():
            floor_check_task.cancel()

        if human_speech_start is None:
            human_speech_start = timestamp_now()

        controller.process_audio_state(True)
        print("\nHuman speech started; floor check reset.")

    async def on_student_speech_end(event):
        """Save recognized text and start a fresh floor check."""

        nonlocal human_speech_start
        nonlocal floor_check_task
        nonlocal incomplete_wait_expired

        if controller.robot_is_speaking:
            return

        text = (event.get("text") or "").strip()
        language = event.get("language", "")
        end_time = timestamp_now()

        controller.process_audio_state(False)

        if text:
            print("\nRecognized speech segment:")
            print(text)

            start_time = human_speech_start or end_time
            save_turn(
                start_time,
                end_time,
                "Human",
                "Unknown",
                text,
                language,
            )
            pending_segments.append({
                "text": text,
                "language": language,
            })

        human_speech_start = None
        incomplete_wait_expired = False

        if floor_check_task and not floor_check_task.done():
            floor_check_task.cancel()

        floor_check_task = asyncio.create_task(
            mark_floor_clear(speech_revision)
        )

    async def on_listening_end(event):
        cause = event.get("cause", "")
        print(f"\nFurhat listening ended. Cause: {cause}")

    async def on_robot_speech_start(event):
        nonlocal robot_speech_start
        robot_speech_start = timestamp_now()
        print("\nAnna started speaking.")

    async def on_robot_speech_end(event):
        nonlocal robot_speech_start
        nonlocal robot_speech_end_received

        text = (event.get("text") or "").strip()
        end_time = timestamp_now()

        save_turn(
            robot_speech_start or end_time,
            end_time,
            "Robot",
            "Furhat",
            text,
        )

        robot_speech_start = None
        robot_speech_end_received = True
        speech_finished_event.set()
        print("Anna finished speaking.")

    furhat.add_handler(
        Events.response_hear_start,
        on_student_speech_start,
    )
    furhat.add_handler(
        Events.response_hear_end,
        on_student_speech_end,
    )
    furhat.add_handler(
        Events.response_listen_end,
        on_listening_end,
    )
    furhat.add_handler(
        Events.response_speak_start,
        on_robot_speech_start,
    )
    furhat.add_handler(
        Events.response_speak_end,
        on_robot_speech_end,
    )

    async def start_listening():
        """Start continuous listening without discarding pending speech."""

        floor_clear_event.clear()

        await furhat.request_listen_start(
            partial=True,
            concat=False,
            stop_no_speech=False,
            stop_robot_start=True,
            stop_user_end=False,
            resume_robot_end=False,
            end_speech_timeout=END_SPEECH_TIMEOUT,
        )

        print("\nAnna is listening.")

    async def anna_speaks(response_text):
        """Speak the approved response and wait for Furhat to finish."""

        nonlocal robot_speech_start
        nonlocal robot_speech_end_received

        response_text = (response_text or "").strip()
        if not response_text:
            print("No usable response generated; Anna stays silent.")
            return False

        print("\nAnna's response:")
        print(response_text)

        controller.robot_started_speaking()
        speech_finished_event.clear()
        robot_speech_end_received = False
        robot_speech_start = timestamp_now()

        try:
            await furhat.request_speak_text(response_text)
            await asyncio.wait_for(
                speech_finished_event.wait(),
                timeout=ROBOT_SPEECH_TIMEOUT,
            )
        except asyncio.TimeoutError:
            print("Timed out waiting for Anna's speech-end event.")
        except Exception as error:
            print(f"Furhat speech request failed: {error}")
        finally:
            if (
                not robot_speech_end_received
                and robot_speech_start is not None
            ):
                save_turn(
                    robot_speech_start,
                    timestamp_now(),
                    "Robot",
                    "Furhat",
                    response_text,
                )
                robot_speech_start = None

            controller.robot_finished_speaking()

        return True

    try:
        await furhat.connect()
        print("\nConnected to Furhat.")

        await start_listening()

        while True:
            await floor_clear_event.wait()

            if controller.human_is_speaking or not pending_segments:
                floor_clear_event.clear()
                continue

            contribution = combine_segments(pending_segments)
            if not contribution:
                floor_clear_event.clear()
                continue

            looks_incomplete = transcript_looks_incomplete(contribution)
            if looks_incomplete and not incomplete_wait_expired:
                # Keep the text. The next speech onset/end will restart
                # the floor check with the extended wait.
                floor_clear_event.clear()
                continue

            print("\nCompleted human contribution:")
            print(contribution)

            # Only a named request gets the direct-address override.
            # Other complete contributions still reach the controller's
            # normal introvert/extrovert decision.
            named_direct_request = (
                has_anna_name(contribution)
                and controller.is_directly_addressed(contribution)
            )

            revision_before_decision = speech_revision

            if named_direct_request:
                print("Anna was directly addressed by name.")
                should_speak = controller.should_robot_speak(contribution)
            else:
                # Empty text prevents the controller's broad direct-request
                # text patterns from treating a general group question as
                # an automatic direct address. Its persona turn,
                # probability, cooldown, and hard-ceiling rules still run.
                should_speak = controller.should_robot_speak("")

            if (
                revision_before_decision != speech_revision
                or controller.human_is_speaking
                or not floor_clear_event.is_set()
            ):
                print(
                    "A person started speaking during the decision. "
                    "The floor check will restart."
                )
                continue

            conversation_history.append({
                "role": "user",
                "content": contribution,
            })
            conversation_history = conversation_history[-12:]

            # This contribution has now been considered by the controller.
            pending_segments.clear()
            floor_clear_event.clear()
            incomplete_wait_expired = False

            if not should_speak:
                print(
                    "Controller decision: Anna waits; the group continues."
                )
                continue

            # Generate speech only after the controller has approved it.
            response_style = choose_response_style(
                persona,
                addressed_to_robot=named_direct_request,
            )
            print(f"Selected response style: {response_style}")

            revision_before_generation = speech_revision
            response_text = await asyncio.to_thread(
                generate_response,
                conversation_history[:-1],
                contribution,
                persona,
                response_style,
            )

            # Do not speak a stale response if a human started talking
            # while SAIA was generating it.
            if (
                revision_before_generation != speech_revision
                or controller.human_is_speaking
            ):
                print(
                    "A person spoke while Anna's words were being "
                    "prepared. Anna will wait for the next opportunity."
                )
                continue

            spoke = await anna_speaks(response_text)

            if spoke:
                conversation_history.append({
                    "role": "assistant",
                    "content": response_text,
                })
                conversation_history = conversation_history[-12:]

                # Furhat can stop listening when Anna begins speaking.
                await start_listening()

    except asyncio.CancelledError:
        print("\nSession cancelled.")

    except KeyboardInterrupt:
        print("\nKeyboard interruption received.")

    finally:
        print("\nStopping the session...")

        if floor_check_task and not floor_check_task.done():
            floor_check_task.cancel()

        try:
            await furhat.disconnect()
        except Exception as error:
            print(f"Disconnect notice: {error}")

        if not csv_output.closed:
            csv_output.close()

        print(f"Session CSV saved to: {csv_path}")
        print(f"Turns recorded: {turn_number}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped by user.")