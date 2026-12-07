"""
Furhat thesis experiment: contextual LLM plus personality controller.

The LLM:
- Reads the conversation context.
- Decides whether the latest student contribution was directed to Anna.
- Prepares a possible response while the student is speaking.

The turn-taking controller:
- Decides whether Anna should contribute when she was not directly
  addressed.
- Applies the existing introvert or extrovert rules.

Anna waits until Furhat reports that the student turn has ended before
speaking. If SAIA fails to generate a reply, Anna stays silent instead
of repeating a generic fallback sentence.
"""

# =====================================================
# 1. IMPORT REQUIRED LIBRARIES
# =====================================================

import asyncio
import csv
import difflib
import os
import sys
import time

from datetime import datetime
from pathlib import Path

from furhat_realtime_api import AsyncFurhatClient, Events

from llm_response import analyze_turn


# =====================================================
# 2. IMPORT THE TURN-TAKING CONTROLLER
# =====================================================

controller_folder = (
    Path(__file__).resolve().parent.parent
    / "controller_folder"
)

sys.path.append(str(controller_folder))

from controller import TurnTakingController


# =====================================================
# 3. EXPERIMENT CONFIGURATION
# =====================================================

# Choose "introvert" or "extrovert".
PERSONA = "introvert"

# VS Code launch profiles can select the physical robot or the local SDK.
# If no host is supplied, keep the existing local-SDK default.
FURHAT_HOST = os.getenv("FURHAT_HOST", "localhost")

# Silence Furhat waits for before treating speech as finished.
# 4.5 s made Anna answer far too late for a natural conversation.
# The extrovert is quicker to take the floor; the introvert waits longer.
# Lower a value if Anna feels slow; raise it if she cuts students off.
END_SPEECH_TIMEOUTS = {
    "extrovert": 2.5,
    "introvert": 3.5,
}
END_SPEECH_TIMEOUT = END_SPEECH_TIMEOUTS[PERSONA]

# A silence-based system cannot tell a thinking pause from a finished
# turn. When the transcript ends mid-sentence ("... the descriptions
# were"), Anna listens this many extra seconds before deciding the
# student is done. It is used at most once per turn.
CONTINUATION_GRACE_SECONDS = 2.0

# FLOOR CHECK. Before Anna volunteers (controller said "speak", nobody
# called her), she waits this long, counted from the end of the
# student's turn, to see if someone else takes the floor. If anyone
# speaks, she drops her reply and treats that speech as the next turn.
# Together with END_SPEECH_TIMEOUT this means she needs about 4 s of
# silence (extrovert) or 5.5 s (introvert) before speaking unprompted,
# so a 3 s thinking pause no longer lets her in. When a student calls
# her by name she answers without this wait.
FLOOR_WAIT_SECONDS = {
    "extrovert": 1.5,
    "introvert": 2.0,
}

# Maximum time Furhat waits for speech to begin.
NO_SPEECH_TIMEOUT = 8.0

# Maximum time to wait for Anna's speech to finish.
ROBOT_SPEECH_TIMEOUT = 45.0

# Wait for a partial transcript to stop changing before preparing
# a possible response.
PARTIAL_STABILITY_SECONDS = 1.0

# Avoid starting SAIA preparation requests too frequently.
MIN_SECONDS_BETWEEN_PREPARATION_CALLS = 3.0


# =====================================================
# 4. SMALL HELPER FUNCTIONS
# =====================================================

def get_timestamp():
    """Return a local timestamp with timezone and milliseconds."""

    return datetime.now().astimezone().isoformat(
        timespec="milliseconds"
    )


def normalize_transcript(text):
    """Normalize text before comparing partial and final transcripts."""

    return " ".join((text or "").lower().split())


# Words that almost never end a finished thought.
UNFINISHED_ENDINGS = {
    "and", "but", "so", "because", "or", "the", "a", "an", "to", "of",
    "in", "on", "at", "for", "with", "which", "if", "when", "while",
    "as", "is", "was", "were", "are", "be", "been", "i", "we", "they",
    "my", "our", "your", "their", "also", "then", "like", "maybe",
    "about", "from", "by", "than", "would", "could", "should", "will",
    "can", "have", "has", "had", "do", "did", "does", "what", "how",
    "why", "where", "who", "um", "uh", "uhm", "hmm",
}


def sounds_unfinished(text):
    """
    Guess whether a transcript stops in the middle of a thought.

    Furhat's transcripts usually have no punctuation, so this checks
    whether the last word is one that normally continues a sentence.
    A wrong guess only costs Anna a short extra wait.
    """

    text = (text or "").strip()

    if not text or text.endswith((".", "?", "!")):
        return False

    last_word = text.lower().split()[-1].strip(".,;:!?")

    return last_word in UNFINISHED_ENDINGS


def texts_match(partial_text, final_text):
    """
    Decide whether a prepared partial transcript is close enough to the
    final transcript to reuse its prepared reply.

    ASR rarely returns identical text twice (punctuation, one changed
    word), so an exact match almost never worked.
    """

    first = normalize_transcript(partial_text)
    second = normalize_transcript(final_text)

    if not first or not second:
        return False

    return difflib.SequenceMatcher(None, first, second).ratio() >= 0.92


# =====================================================
# 5. MAIN ASYNCHRONOUS EXPERIMENT
# =====================================================

async def main():

    # -------------------------------------------------
    # 5.1 Initialise the personality controller
    # -------------------------------------------------

    persona = PERSONA
    controller = TurnTakingController(persona)

    print("\n========================================")
    print(f"Starting {persona.upper()} Furhat")
    print("========================================")
    print(f"Furhat host: {FURHAT_HOST}")
    print(f"End-speech timeout: {END_SPEECH_TIMEOUT} seconds")
    print("Contextual LLM addressee decision: ENABLED")
    print("Partial-speech response preparation: ENABLED")

    # -------------------------------------------------
    # 5.2 Create the experiment CSV
    # -------------------------------------------------

    project_folder = Path(__file__).resolve().parent.parent
    data_folder = project_folder / "experiment_data"
    data_folder.mkdir(parents=True, exist_ok=True)

    session_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_file = data_folder / f"{persona}_session_{session_time}.csv"

    csv_columns = [
        "turn_number",
        "start_time",
        "end_time",
        "duration_seconds",
        "speaker_type",
        "speaker_id",
        "transcript",
        "language",
        "condition",
        "response_shape",
        "response_delay_seconds",
    ]

    csv_output = open(
        csv_file,
        mode="w",
        newline="",
        encoding="utf-8",
    )

    csv_writer = csv.DictWriter(
        csv_output,
        fieldnames=csv_columns,
    )

    csv_writer.writeheader()
    csv_output.flush()

    print("\nExperiment data will be saved to:")
    print(csv_file)

    # A second CSV records every decision Anna makes, including the
    # times she stays silent. Use it to check how the controller behaves.
    decision_file = data_folder / f"{persona}_decisions_{session_time}.csv"

    decision_columns = [
        "timestamp",
        "student_message",
        "addressed_to_robot",
        "classification_ok",
        "decision",
        "response_shape",
        "human_turns_since_robot",
        "speaking_chance",
        "seconds_since_robot",
    ]

    decision_output = open(
        decision_file,
        mode="w",
        newline="",
        encoding="utf-8",
    )

    decision_writer = csv.DictWriter(
        decision_output,
        fieldnames=decision_columns,
    )

    decision_writer.writeheader()
    decision_output.flush()

    print("Decision log will be saved to:")
    print(decision_file)

    # -------------------------------------------------
    # 5.3 Conversation and event state
    # -------------------------------------------------

    turn_number = 0
    human_speech_start_time = None
    robot_speech_start_time = None

    # Final transcripts received during the current listening session.
    pending_student_segments = []

    # Conversation context passed to SAIA.
    conversation_history = []

    # Coordinate the asynchronous main loop with Furhat events.
    listening_finished = asyncio.Event()
    speech_finished = asyncio.Event()

    robot_speech_end_received = False

    # Shape (length/type) of Anna's last spoken reply, so the next
    # reply can be different.
    last_spoken_shape = None

    # When Furhat's last listening session ended, to measure how long
    # Anna takes to start speaking.
    listening_end_monotonic = None

    # Details about the reply Anna is about to speak, for the CSV.
    current_robot_meta = {}

    # Partial ASR and response-preparation state.
    latest_partial_text = ""
    prepared_partial_text = ""
    prepared_analysis = None
    partial_revision = 0
    partial_prepare_task = None
    last_preparation_started = 0.0

    # -------------------------------------------------
    # 5.4 CSV logging
    # -------------------------------------------------

    def save_turn(
        start_time,
        end_time,
        speaker_type,
        speaker_id,
        transcript,
        language="",
    ):
        """Save one completed human or robot contribution."""

        nonlocal turn_number

        turn_number += 1

        duration = (
            datetime.fromisoformat(end_time)
            - datetime.fromisoformat(start_time)
        ).total_seconds()

        csv_writer.writerow(
            {
                "turn_number": turn_number,
                "start_time": start_time,
                "end_time": end_time,
                "duration_seconds": round(duration, 3),
                "speaker_type": speaker_type,
                "speaker_id": speaker_id,
                "transcript": transcript,
                "language": language,
                "condition": persona,
                "response_shape": (
                    current_robot_meta.get("response_shape", "")
                    if speaker_type == "Robot" else ""
                ),
                "response_delay_seconds": (
                    current_robot_meta.get("response_delay_seconds", "")
                    if speaker_type == "Robot" else ""
                ),
            }
        )

        # Flush each turn so it is saved even if the session stops early.
        csv_output.flush()

        print(f"\nSaved {speaker_type} turn {turn_number}.")

    def log_decision(student_message, analysis, decision, shape=""):
        """Record one decision, including times Anna stays silent."""

        seconds_since_robot = time.time() - getattr(
            controller,
            "last_robot_spoken_time",
            time.time(),
        )

        decision_writer.writerow(
            {
                "timestamp": get_timestamp(),
                "student_message": student_message,
                "addressed_to_robot": analysis.get(
                    "addressed_to_robot", False
                ),
                "classification_ok": analysis.get(
                    "classification_ok", True
                ),
                "decision": decision,
                "response_shape": shape,
                "human_turns_since_robot": getattr(
                    controller,
                    "human_turns_since_last_robot_turn",
                    "",
                ),
                "speaking_chance": round(
                    getattr(controller, "current_speaking_chance", 0.0),
                    2,
                ),
                "seconds_since_robot": round(seconds_since_robot, 1),
            }
        )
        decision_output.flush()

    # -------------------------------------------------
    # 5.5 Connect to Furhat
    # -------------------------------------------------

    furhat = AsyncFurhatClient(host=FURHAT_HOST)
    furhat.set_logging_level("DEBUG")

    await furhat.connect()

    print("\nSuccessfully connected to Furhat!")

    # =================================================
    # 6. PARTIAL TRANSCRIPT AND SPEECH EVENTS
    # =================================================

    async def prepare_from_stable_partial(text, revision):
        """
        Wait until a partial transcript stops changing, then ask SAIA
        to classify it and prepare a possible response.

        This function never makes Anna speak. Her response can only be
        used by the main loop after the listening session has ended.
        """

        nonlocal prepared_partial_text
        nonlocal prepared_analysis
        nonlocal last_preparation_started

        await asyncio.sleep(PARTIAL_STABILITY_SECONDS)

        # Ignore this partial if a newer one arrived during the wait.
        if revision != partial_revision:
            return

        if normalize_transcript(text) != normalize_transcript(
            latest_partial_text
        ):
            return

        # Avoid sending very short fragments such as "I think".
        if len(text.split()) < 3:
            return

        now = time.monotonic()

        if (
            now - last_preparation_started
            < MIN_SECONDS_BETWEEN_PREPARATION_CALLS
        ):
            return

        last_preparation_started = now

        print("\nPreparing a possible response from partial speech...")
        print("Current partial transcript:")
        print(text)

        try:
            # SAIA is synchronous, so run it in a worker thread. This
            # keeps Furhat's asynchronous event loop responsive.
            analysis = await asyncio.to_thread(
                analyze_turn,
                conversation_history.copy(),
                text,
                persona,
                last_spoken_shape,
            )

        except Exception as error:
            print("\nPartial response preparation failed:")
            print(error)
            return

        # Store this result only if the partial is still current.
        if revision == partial_revision:
            prepared_partial_text = text
            prepared_analysis = analysis

            print("A possible response has been prepared.")
            print(
                "Current LLM addressee judgment:",
                analysis["addressed_to_robot"],
            )

            if not analysis.get("response"):
                print(
                    "SAIA did not prepare a usable reply for this partial."
                )

    async def on_student_speech_partial(event):
        """Receive interim ASR text while the student is speaking."""

        nonlocal latest_partial_text
        nonlocal partial_revision
        nonlocal partial_prepare_task

        if controller.robot_is_speaking:
            return

        text = (event.get("text") or "").strip()

        if not text:
            return

        latest_partial_text = text
        partial_revision += 1
        this_revision = partial_revision

        # Cancel the previous debounce timer. If its SAIA request has
        # already started, its old result will not replace a newer one.
        if partial_prepare_task and not partial_prepare_task.done():
            partial_prepare_task.cancel()

        partial_prepare_task = asyncio.create_task(
            prepare_from_stable_partial(text, this_revision)
        )

    async def on_student_speech_start(event):
        """Record when a human speech contribution begins."""

        nonlocal human_speech_start_time

        if controller.robot_is_speaking:
            return

        if human_speech_start_time is None:
            human_speech_start_time = get_timestamp()

        print("\nStudent started speaking.")
        controller.process_audio_state(True)

    async def on_student_speech_end(event):
        """Save a final ASR segment from a human speech contribution."""

        nonlocal human_speech_start_time

        if controller.robot_is_speaking:
            return

        student_text = (event.get("text") or "").strip()
        language = event.get("language", "")
        end_time = get_timestamp()

        if not student_text:
            return

        print("\nFinal recognised student speech:")
        print(student_text)

        controller.process_audio_state(False)

        if human_speech_start_time is not None:
            save_turn(
                start_time=human_speech_start_time,
                end_time=end_time,
                speaker_type="Human",
                speaker_id="Unknown",
                transcript=student_text,
                language=language,
            )

        pending_student_segments.append(
            {
                "text": student_text,
                "language": language,
            }
        )

        human_speech_start_time = None

    async def on_listening_end(event):
        """Wake the main loop when Furhat's listening session ends."""

        nonlocal listening_end_monotonic

        cause = event.get("cause", "")
        listening_end_monotonic = time.monotonic()
        print(f"\nListening ended. Cause: {cause}")
        listening_finished.set()

    # =================================================
    # 7. ROBOT SPEECH EVENTS
    # =================================================

    async def on_robot_speech_start(event):
        """Record when Anna begins speaking."""

        nonlocal robot_speech_start_time

        robot_speech_start_time = get_timestamp()

        if listening_end_monotonic is not None:
            current_robot_meta["response_delay_seconds"] = round(
                time.monotonic() - listening_end_monotonic,
                2,
            )

        print("\nAnna started speaking.")

    async def on_robot_speech_end(event):
        """Log Anna's speech and wake the robot-speech waiter."""

        nonlocal robot_speech_start_time
        nonlocal robot_speech_end_received

        robot_text = (event.get("text") or "").strip()
        end_time = get_timestamp()

        print("\nAnna finished speaking.")

        if robot_speech_start_time is not None:
            save_turn(
                start_time=robot_speech_start_time,
                end_time=end_time,
                speaker_type="Robot",
                speaker_id="Furhat",
                transcript=robot_text,
                language="",
            )
            robot_speech_start_time = None

        robot_speech_end_received = True
        speech_finished.set()

    # =================================================
    # 8. REGISTER REALTIME API HANDLERS
    # =================================================

    furhat.add_handler(
        Events.response_hear_start,
        on_student_speech_start,
    )

    furhat.add_handler(
        Events.response_hear_partial,
        on_student_speech_partial,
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

    # =================================================
    # 9. START AND RESTART LISTENING
    # =================================================

    async def start_listening(no_speech_timeout=None):
        """
        Start listening with interim ASR enabled.

        partial=True lets SAIA prepare a possible response while the
        student speaks. Anna still waits for the completed turn before
        speaking.
        """

        nonlocal latest_partial_text
        nonlocal prepared_partial_text
        nonlocal prepared_analysis
        nonlocal partial_revision
        nonlocal partial_prepare_task

        listening_finished.clear()

        # Clear the old response preparation before the next turn.
        latest_partial_text = ""
        prepared_partial_text = ""
        prepared_analysis = None
        partial_revision += 1

        if partial_prepare_task and not partial_prepare_task.done():
            partial_prepare_task.cancel()

        await furhat.request_listen_start(
            partial=True,
            concat=True,
            stop_no_speech=True,
            stop_robot_start=True,
            stop_user_end=True,
            resume_robot_end=False,
            no_speech_timeout=no_speech_timeout or NO_SPEECH_TIMEOUT,
            end_speech_timeout=END_SPEECH_TIMEOUT,
        )

        print("\n================================")
        print("ANNA IS LISTENING")
        print("================================")

    # =================================================
    # 10. COLLECT THE COMPLETE HUMAN CONTRIBUTION
    # =================================================

    def collect_student_contribution():
        """Combine final ASR segments from the current listening session."""

        nonlocal pending_student_segments

        if not pending_student_segments:
            return ""

        complete_message = " ".join(
            segment["text"]
            for segment in pending_student_segments
        ).strip()

        pending_student_segments = []

        print("\n================================")
        print("COMPLETE STUDENT CONTRIBUTION")
        print("================================")
        print(complete_message)

        return complete_message

    # =================================================
    # 11. GET THE FINAL CONTEXTUAL LLM DECISION
    # =================================================

    async def get_final_turn_analysis(student_message):
        """
        Reuse the prepared analysis when its transcript is almost the
        same as the final ASR transcript. Otherwise analyze the final
        transcript with the current conversation context.
        """

        if (
            prepared_analysis is not None
            and texts_match(prepared_partial_text, student_message)
        ):
            print(
                "\nUsing the response prepared while the student "
                "was speaking."
            )
            return prepared_analysis

        print(
            "\nChecking the completed turn with SAIA "
            "and the conversation context..."
        )

        return await asyncio.to_thread(
            analyze_turn,
            conversation_history.copy(),
            student_message,
            persona,
            last_spoken_shape,
        )

    # =================================================
    # 12. SPEAK AN LLM-GENERATED RESPONSE
    # =================================================

    async def robot_speak(response_text):
        """
        Speak the response generated by SAIA.

        If SAIA did not provide a response, Anna stays silent instead
        of saying the same generic fallback on every turn.
        """

        nonlocal robot_speech_start_time
        nonlocal robot_speech_end_received

        if not response_text or not response_text.strip():
            print(
                "\nAnna will stay silent because SAIA did not generate "
                "a usable response."
            )
            return None

        print("\n================================")
        print("ANNA IS PREPARING TO SPEAK")
        print("================================")
        print(response_text)

        controller.robot_started_speaking()

        speech_finished.clear()
        robot_speech_end_received = False
        robot_speech_start_time = get_timestamp()

        try:
            await furhat.request_speak_text(response_text)

            print("\nWaiting for Anna to finish speaking...")

            await asyncio.wait_for(
                speech_finished.wait(),
                timeout=ROBOT_SPEECH_TIMEOUT,
            )

        except asyncio.TimeoutError:
            print(
                "\nWARNING: Timed out while waiting for "
                "the robot speech-end event."
            )

        except Exception as error:
            print("\nFURHAT SPEECH ERROR:")
            print(error)

        finally:
            # If Furhat did not send the normal speech-end event,
            # still save the attempted robot turn to the CSV.
            if (
                not robot_speech_end_received
                and robot_speech_start_time is not None
            ):
                save_turn(
                    start_time=robot_speech_start_time,
                    end_time=get_timestamp(),
                    speaker_type="Robot",
                    speaker_id="Furhat",
                    transcript=response_text,
                    language="",
                )
                robot_speech_start_time = None

            controller.robot_finished_speaking()

        return response_text

    # =================================================
    # 13. MAIN CONVERSATION LOOP
    # =================================================

    # Speech heard during the floor check, to be handled as the next turn.
    carried_over = None

    try:
        # Anna introduces herself and the discussion before listening.
        introduction = (
            "Hi, I'm Anna. I'll be joining you for today's sprint "
            "retrospective. We'll talk about what went well, what didn't "
            "go well, and what we could improve for the next sprint. "
            "Please share your thoughts with one another, and I'll join "
            "the conversation too."
        )

        print("\nPlaying Anna's introduction...")
        await robot_speak(introduction)

        conversation_history.append(
            {
                "role": "assistant",
                "content": introduction,
            }
        )

        await start_listening()

        while True:
            if carried_over is not None:
                student_message = carried_over
                carried_over = None
            else:
                # Wait until Furhat reports that the listening ended.
                await listening_finished.wait()

                print("\nListening session completed.")

                student_message = collect_student_contribution()

                if not student_message:
                    print("\nNo student contribution detected.")
                    await start_listening()
                    continue

            # If the student stopped mid-sentence, listen a little longer
            # before treating the turn as finished.
            if sounds_unfinished(student_message):
                print(
                    "\nThe contribution sounds unfinished. Waiting "
                    f"{CONTINUATION_GRACE_SECONDS} seconds for the "
                    "student to continue..."
                )

                await start_listening(
                    no_speech_timeout=CONTINUATION_GRACE_SECONDS
                )
                await listening_finished.wait()

                continuation = collect_student_contribution()

                if continuation:
                    student_message = (
                        f"{student_message} {continuation}".strip()
                    )
                    print("The student continued; merged into one turn.")

            # The listening session is over, so nobody is speaking now.
            # This also clears a "speaking" flag left behind by speech
            # events that produced no text.
            controller.human_is_speaking = False

            # Count this completed human turn in the controller every
            # time, including turns addressed to Anna.
            controller.update_turn_completion()

            # SAIA classifies the latest contribution and prepares a reply.
            analysis = await get_final_turn_analysis(student_message)

            print("\nLLM turn understanding:")
            print("Intent:", analysis.get("intent", "uncertain"))
            print("Reason:", analysis.get("reason", ""))
            print(
                "Was the contribution directed to Anna?",
                analysis.get("addressed_to_robot", False),
            )

            if not analysis.get("classification_ok", True):
                print(
                    "The addressee result is uncertain; the personality "
                    "controller will make its normal decision."
                )

            # Save every completed student contribution in the LLM context.
            conversation_history.append(
                {
                    "role": "user",
                    "content": student_message,
                }
            )

            # Decision 1: direct address overrides the personality chance.
            if analysis.get("addressed_to_robot", False):
                should_speak = True
                decision_label = "addressed"
                print(
                    "\nDecision: the student addressed Anna. "
                    "Anna should respond."
                )

            # Decision 2: otherwise use the selected personality controller.
            else:
                print(
                    "\nThe student was not judged to be addressing Anna."
                )
                print(
                    "Checking the existing personality controller..."
                )

                # Contextual addressee classification is handled by SAIA.
                should_speak = controller.should_robot_speak()
                decision_label = (
                    "controller_speak" if should_speak
                    else "controller_wait"
                )

            reply_shape = analysis.get("response_shape", "")

            # Floor check: only for unprompted replies.
            if should_speak and decision_label == "controller_speak":
                already_waited = (
                    time.monotonic() - listening_end_monotonic
                    if listening_end_monotonic is not None else 0.0
                )
                remaining = FLOOR_WAIT_SECONDS[persona] - already_waited

                if remaining > 0.3:
                    print(
                        f"\nFloor check: waiting {remaining:.1f} s to "
                        "see if someone else speaks..."
                    )
                    await start_listening(no_speech_timeout=remaining)
                    await listening_finished.wait()
                    taken = collect_student_contribution()

                    if taken:
                        print("The floor was taken. Anna stays quiet.")
                        log_decision(
                            student_message, analysis, "floor_taken", ""
                        )
                        carried_over = taken
                        continue

            if should_speak and not analysis.get("response"):
                decision_label += "_but_no_reply"

            log_decision(
                student_message,
                analysis,
                decision_label,
                reply_shape if should_speak else "",
            )

            if should_speak:
                current_robot_meta.clear()
                current_robot_meta["response_shape"] = reply_shape

                response_text = await robot_speak(
                    analysis.get("response", "")
                )

                current_robot_meta.clear()

                # Save only a response Anna actually attempted to speak.
                if response_text:
                    last_spoken_shape = reply_shape

                    conversation_history.append(
                        {
                            "role": "assistant",
                            "content": response_text,
                        }
                    )

            else:
                print(
                    "\nController decision: Anna remains silent."
                )

            # Start listening for the next student contribution.
            await start_listening()

    except asyncio.CancelledError:
        # Avoid printing a long asyncio traceback for a normal stop.
        print("\nExperiment stopping...")

    except KeyboardInterrupt:
        print("\nKeyboard interruption received.")

    finally:
        print("\nStopping experiment and cleaning up...")

        if partial_prepare_task and not partial_prepare_task.done():
            partial_prepare_task.cancel()

        try:
            await furhat.disconnect()
        except Exception as error:
            print("\nDisconnect warning:")
            print(error)

        if not csv_output.closed:
            csv_output.close()

        if not decision_output.closed:
            decision_output.close()

        print("\n================================")
        print("EXPERIMENT SESSION FINISHED")
        print("================================")
        print("Furhat disconnected.")
        print("CSV data saved to:")
        print(csv_file)
        print("Total recorded turns:", turn_number)
        print("Conversation messages:", len(conversation_history))


# =====================================================
# 14. START THE EXPERIMENT
# =====================================================

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        # asyncio.run may surface Ctrl+C after cancelling the main task.
        print("\nExperiment stopped by the user.")
