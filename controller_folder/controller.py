"""
Turn-Taking Controller for the Furhat Thesis Experiment

Purpose:
--------
This controller determines WHEN Anna should speak during a
conversation involving three human participants and the robot.

Two interaction conditions are implemented:

1. EXTROVERT
   - More proactive
   - Can speak after one human turn
   - Higher initial speaking probability
   - Shorter cooldown

2. INTROVERT
   - More reserved
   - Waits for at least three human turns
   - Lower initial speaking probability
   - Longer cooldown

IMPORTANT:
----------
Both conditions share the same direct-address rule.

Anna responds to a clear question or request directed to her.
A participant can say Anna's name, but does not have to.
Examples include "Anna, what do you think?" and
"Why don't you speak?"

The controller does NOT identify human emotions, vocal tone,
or individual speakers. It uses the transcribed text and
turn-taking events supplied by the Furhat Realtime API.
"""

import time
import random
import re


class TurnTakingController:

    # =====================================================
    # 1. INITIALISE THE CONTROLLER
    # =====================================================

    def __init__(self, persona):

        """
        Initialise the controller according to the selected
        experimental condition.

        persona must be either:
            "introvert"
            "extrovert"
        """

        # -------------------------------------------------
        # EXTROVERT CONFIGURATION
        # -------------------------------------------------

        if persona == "extrovert":

            self.required_human_turns = 1

            self.base_speaking_chance = 0.65

            self.minimum_cooldown_time = 10

            self.hard_ceiling = 45

            self.escalation_step = 0.15

        # -------------------------------------------------
        # INTROVERT CONFIGURATION
        # -------------------------------------------------

        elif persona == "introvert":

            self.required_human_turns = 3

            self.base_speaking_chance = 0.35

            self.minimum_cooldown_time = 20

            self.hard_ceiling = 90

            self.escalation_step = 0.15

        else:

            raise ValueError(
                "Persona must be either 'introvert' or 'extrovert'."
            )

        self.persona = persona

        # =================================================
        # 2. INITIALISE CONVERSATION STATE
        # =================================================

        # Tracks whether a human is currently speaking.
        self.human_is_speaking = False

        # Tracks whether Anna is currently speaking.
        self.robot_is_speaking = False

        # Stores the time when a human turn ended.
        self.pending_turn_completion_time = None

        # Counts completed human turns since Anna last spoke.
        self.human_turns_since_last_robot_turn = 0

        # Store the experiment start time.
        self.experiment_start_time = time.time()

        # Store the last time Anna finished speaking.
        self.last_robot_spoken_time = self.experiment_start_time

        # Current speaking probability.
        self.current_speaking_chance = self.base_speaking_chance

        # Prevents the controller from evaluating the same
        # completed human-turn count repeatedly.
        self.last_evaluated_turn_count = 0

        # =================================================
        # 3. DISPLAY INITIAL CONFIGURATION
        # =================================================

        print("\n================================")
        print(f"Controller initialized: {persona.upper()}")
        print(f"Speaking probability: {self.base_speaking_chance}")
        print(f"Required human turns: {self.required_human_turns}")
        print(f"Cooldown: {self.minimum_cooldown_time}s")
        print(f"Hard ceiling: {self.hard_ceiling}s")
        print("Direct-address override: ENABLED")
        print("Robot name for direct address: Anna")
        print("Name is optional for clear direct requests.")
        print("================================\n")

    # =====================================================
    # 4. DETECT WHETHER A PARTICIPANT ADDRESSES ANNA
    # =====================================================

    def is_directly_addressed(self, text):

        """
        Detects a clear question or request directed to Anna.

        Saying Anna's name is optional.

        Examples:
            "Anna, what do you think?"
            "What do you think?"
            "Why don't you speak?"
            "Can you explain this?"
            "Anna, can you help us?"

        The speech recogniser may transcribe Anna as "Ana",
        so both spellings are checked.

        This is text-based detection, NOT voice-tone detection.
        """

        if not text:
            return False

        text = text.lower().strip()

        # Common spellings the speech recogniser may return.
        name_patterns = [
            r"\banna\b",
            r"\bana\b"
        ]

        name_detected = any(
            re.search(pattern, text)
            for pattern in name_patterns
        )

        # Phrases that indicate a question or request.
        # These are used when Anna's name was spoken.
        request_patterns = [

            r"\bwhat do you think\b",
            r"\bwhat do you say\b",
            r"\bdo you think\b",
            r"\bdo you have\b",

            r"\bcan you\b",
            r"\bcould you\b",
            r"\bwould you\b",
            r"\bwill you\b",

            r"\bplease\b",
            r"\bexplain\b",
            r"\bsuggest\b",
            r"\bhelp us\b",
            r"\btell us\b",

            r"\byour opinion\b",
            r"\bany idea\b",
            r"\bwhat is your\b",
            r"\bhow would you\b",
            r"\bwhat about you\b",

            r"\bwhy don['’]?t you\b",
            r"\banswer us\b",
            r"\bshare your thoughts\b"
        ]

        request_detected = any(
            re.search(pattern, text)
            for pattern in request_patterns
        )

        # If Anna's name is present, a request phrase must
        # also be present to activate the direct-address rule.
        named_request = name_detected and request_detected

        # When Anna's name is not spoken, look for wording
        # that can still clearly function as a direct request.
        # A few broad phrases (such as "can you") may also occur
        # between students, so check the ASR transcript when testing.
        no_name_request_patterns = [

            r"\bwhat do you think\b",
            r"\bwhat do you say\b",
            r"\bdo you think\b",
            r"\bdo you have\b",

            r"\bcan you\b",
            r"\bcould you\b",
            r"\bwould you\b",
            r"\bwill you\b",

            r"\bexplain\b",
            r"\bsuggest\b",
            r"\bhelp us\b",
            r"\btell us\b",

            r"\byour opinion\b",
            r"\bany idea\b",
            r"\bwhat is your\b",
            r"\bhow would you\b",
            r"\bwhat about you\b",

            r"\bwhy don['’]?t you\b",
            r"\banswer us\b",
            r"\bshare your thoughts\b"
        ]

        unnamed_request = any(
            re.search(pattern, text)
            for pattern in no_name_request_patterns
        )

        # A request is treated as directed to Anna if either:
        #   1. Anna's name and a request phrase are detected; or
        #   2. A direct-request phrase is detected without her name.
        if named_request or unnamed_request:

            print("\n================================")
            print("DIRECT ADDRESS DETECTED!")

            if name_detected:
                print("Anna's name and a request were detected.")
            else:
                print("A direct request was detected without her name.")

            print("Overriding normal turn-taking rules.")
            print("================================\n")

            return True

        return False

    # =====================================================
    # 5. TRACK HUMAN SPEECH ACTIVITY
    # =====================================================

    def process_audio_state(self, human_speaking):

        """
        Called by the Furhat Realtime API event handlers.

        human_speaking = True:
            A participant has started speaking.

        human_speaking = False:
            A participant has finished speaking.

        A completed turn is confirmed later when the
        controller evaluates the conversation.
        """

        if human_speaking:

            self.human_is_speaking = True

            # Reset pending completion if speech resumes.
            self.pending_turn_completion_time = None

        else:

            self.human_is_speaking = False

            # Record the time when speech ended.
            if self.pending_turn_completion_time is None:

                self.pending_turn_completion_time = time.time()

    # =====================================================
    # 6. CONFIRM COMPLETED HUMAN TURNS
    # =====================================================

    def update_turn_completion(self):

        """
        Confirms a human turn after the speech-end event.

        The Furhat Realtime API already uses the configured
        end_speech_timeout to determine when speech has ended.

        Therefore, this controller does not introduce another
        independent silence timer.
        """

        if self.pending_turn_completion_time is None:
            return

        if time.time() >= self.pending_turn_completion_time:

            self.human_turns_since_last_robot_turn += 1

            print(
                "Human turn confirmed. "
                f"Completed human turns: "
                f"{self.human_turns_since_last_robot_turn}"
            )

            self.pending_turn_completion_time = None

    # =====================================================
    # 7. DECIDE WHETHER ANNA SHOULD SPEAK
    # =====================================================

    def should_robot_speak(self, student_text=""):

        """
        Main decision-making function.

        Returns:
            True  -> Anna should speak.
            False -> Anna should continue listening.

        Decision priority:

        1. Never interrupt ongoing speech.
        2. Respond to clear direct requests, with or without
           Anna's name.
        3. Check the minimum required human turns.
        4. Check the hard ceiling.
        5. Check cooldown.
        6. Apply probability-based turn-taking.
        """

        current_time = time.time()

        # First, update the number of completed human turns.
        self.update_turn_completion()

        # -------------------------------------------------
        # PRIORITY 1: AVOID INTERRUPTING SPEECH
        # -------------------------------------------------

        if self.human_is_speaking:
            return False

        if self.robot_is_speaking:
            return False

        # Wait until the current contribution is complete.
        if self.pending_turn_completion_time is not None:
            return False

        # -------------------------------------------------
        # PRIORITY 2: DIRECT-ADDRESS OVERRIDE
        # -------------------------------------------------

        # This rule applies equally to both personalities.
        # A clear direct request overrides the normal thresholds.

        if self.is_directly_addressed(student_text):

            self.last_evaluated_turn_count = (
                self.human_turns_since_last_robot_turn
            )

            print("Controller decision: DIRECT RESPONSE")

            return True

        # -------------------------------------------------
        # PRIORITY 3: MINIMUM HUMAN TURN REQUIREMENT
        # -------------------------------------------------

        if (
            self.human_turns_since_last_robot_turn
            < self.required_human_turns
        ):

            return False

        # Only evaluate a new human-turn count once.
        if (
            self.human_turns_since_last_robot_turn
            == self.last_evaluated_turn_count
        ):

            return False

        # Calculate the time since Anna last spoke.
        time_since_robot = (
            current_time - self.last_robot_spoken_time
        )

        # -------------------------------------------------
        # PRIORITY 4: HARD CEILING
        # -------------------------------------------------

        # If the maximum waiting time has passed, Anna
        # speaks at the next eligible decision opportunity.

        if time_since_robot >= self.hard_ceiling:

            print(
                f"[{self.persona.upper()}] "
                f"Hard ceiling reached: {time_since_robot:.1f}s"
            )

            self.last_evaluated_turn_count = (
                self.human_turns_since_last_robot_turn
            )

            return True

        # -------------------------------------------------
        # PRIORITY 5: COOLDOWN
        # -------------------------------------------------

        if time_since_robot < self.minimum_cooldown_time:

            print(
                f"[{self.persona.upper()}] "
                f"Cooldown active: {time_since_robot:.1f}s"
            )

            self.last_evaluated_turn_count = (
                self.human_turns_since_last_robot_turn
            )

            return False

        # -------------------------------------------------
        # PRIORITY 6: PROBABILITY-BASED DECISION
        # -------------------------------------------------

        self.last_evaluated_turn_count = (
            self.human_turns_since_last_robot_turn
        )

        random_value = random.random()

        print(
            f"[{self.persona.upper()}] "
            f"Speaking probability: "
            f"{self.current_speaking_chance:.2f}"
        )

        print(
            f"[{self.persona.upper()}] "
            f"Random value: {random_value:.2f}"
        )

        if random_value < self.current_speaking_chance:

            print(
                f"[{self.persona.upper()}] "
                "Decision: ROBOT WILL SPEAK"
            )

            return True

        else:

            print(
                f"[{self.persona.upper()}] "
                "Decision: ROBOT WILL WAIT"
            )

            # Increase the probability for the next
            # eligible human-turn opportunity.
            self.current_speaking_chance = min(
                1.0,
                self.current_speaking_chance
                + self.escalation_step
            )

            return False

    # =====================================================
    # 8. RECORD WHEN ANNA STARTS SPEAKING
    # =====================================================

    def robot_started_speaking(self):

        self.robot_is_speaking = True

        print(
            f"[{self.persona.upper()}] "
            "Robot started speaking."
        )

    # =====================================================
    # 9. RESET CONTROLLER AFTER ANNA FINISHES SPEAKING
    # =====================================================

    def robot_finished_speaking(self):

        """
        Called after Anna finishes her spoken contribution.

        The speaking probability returns to its initial value.
        The human-turn counter is reset.
        The cooldown timer starts again.
        """

        self.robot_is_speaking = False

        self.last_robot_spoken_time = time.time()

        self.human_turns_since_last_robot_turn = 0

        self.last_evaluated_turn_count = 0

        self.current_speaking_chance = (
            self.base_speaking_chance
        )

        self.pending_turn_completion_time = None

        print(
            f"[{self.persona.upper()}] "
            "Robot finished speaking. Controller reset."
        )