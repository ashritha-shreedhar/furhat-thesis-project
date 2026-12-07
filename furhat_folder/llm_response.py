"""
SAIA addressee classification and response generation for Anna.

These are separate jobs:
1. Decide whether the student was speaking to Anna.
2. Write a natural reply to the student's contribution.

The reply LENGTH and TYPE (one, two or three sentences, or an answer
followed by a question) is chosen here in code, with different weights
for the introvert and extrovert conditions. The LLM is then told exactly
which shape to write. This is more reliable than asking the model to
"vary its answers", and the chosen shape can be logged for analysis.

The classifier returns YES or NO instead of JSON. This avoids making
Anna's spoken reply depend on the model returning perfectly formatted JSON.
"""

import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


# Load the API key from furhat_folder/.env.
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(env_path)

API_KEY = os.getenv("SAIA_API_KEY")

if not API_KEY:
    raise ValueError(
        "SAIA_API_KEY was not found. Check the .env file "
        "inside furhat_folder."
    )


# Connect to the SAIA OpenAI-compatible API.
client = OpenAI(
    api_key=API_KEY,
    base_url="https://chat-ai.academiccloud.de/v1",
    timeout=45.0,
)

MODEL = "qwen3-30b-a3b-instruct-2507"


# =====================================================
# STUDY TASK (edit this to match your final study task)
# =====================================================

TASK_CONTEXT = """
Three students are holding a short sprint-retrospective discussion about
their recent group work. They talk about three things: what went well,
what did not go well, and ideas for improvement. Anna is a fourth
participant in the conversation. She is not a teacher, a facilitator, or
a note-taker: she does not run the agenda, assign tasks, or summarise
the whole discussion. Anna has not worked on the students' project
herself, so she must never claim to have done any of the work or to
remember events from it.
"""


# =====================================================
# RESPONSE SHAPES
# =====================================================

# Each shape tells the LLM exactly what kind of reply to write.
RESPONSE_SHAPES = {
    "one_sentence": {
        "instruction": (
            "Write exactly ONE short, natural spoken sentence. "
            "Use simple everyday words and one clear thought."
        ),
        "max_sentences": 1,
        "ends_with_question": False,
    },
    "two_sentences": {
        "instruction": (
            "Write exactly TWO short, natural spoken sentences. "
            "Respond to one specific detail, then add one related thought. "
            "Do not ask a question."
        ),
        "max_sentences": 2,
        "ends_with_question": False,
    },
    "three_sentences": {
        "instruction": (
            "Write exactly THREE short, natural spoken sentences. "
            "Use one simple thought per sentence. "
            "Keep each sentence brief and connected to what the students said. "
            "Do not ask a question."
        ),
        "max_sentences": 3,
        "ends_with_question": False,
    },
    "answer_then_question": {
        "instruction": (
            "Write one or two short sentences that respond directly to a "
            "specific detail, then ask ONE brief, relevant question. "
            "Use natural spoken language and end with a question mark."
        ),
        "max_sentences": 3,
        "ends_with_question": True,
    },
}

# How likely each shape is for each personality. Each row sums to 1.
SHAPE_WEIGHTS = {
    "extrovert": {
        "one_sentence": 0.15,
        "two_sentences": 0.30,
        "three_sentences": 0.25,
        "answer_then_question": 0.30,
    },
    "introvert": {
        "one_sentence": 0.40,
        "two_sentences": 0.35,
        "three_sentences": 0.05,
        "answer_then_question": 0.20,
    },
}


def choose_response_shape(personality, last_shape=None):
    """
    Pick a response shape using the personality's weights.

    The shape Anna used last time is made much less likely, so she does
    not fall into a pattern such as two sentences every time.
    """

    if personality not in SHAPE_WEIGHTS:
        raise ValueError("Personality must be 'introvert' or 'extrovert'.")

    weights = dict(SHAPE_WEIGHTS[personality])

    if last_shape in weights:
        weights[last_shape] *= 0.25

    names = list(weights)
    return random.choices(
        names,
        weights=[weights[name] for name in names],
        k=1,
    )[0]


def _limit_sentences(text, shape_name):
    """
    Safety net: cut the reply down if the model wrote too many sentences.

    For the question shape, the final question is kept.
    """

    shape = RESPONSE_SHAPES[shape_name]
    max_sentences = shape["max_sentences"]

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s for s in sentences if s]

    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    if shape["ends_with_question"] and sentences[-1].endswith("?"):
        kept = sentences[: max_sentences - 1] + [sentences[-1]]
    else:
        kept = sentences[:max_sentences]

    return " ".join(kept)


def _clean_for_speech(text):
    """Remove formatting that a text-to-speech voice would read aloud."""

    text = text.strip()

    # Remove accidental quotation marks around the whole reply.
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1].strip()

    # Remove Markdown symbols and extra whitespace.
    text = re.sub(r"[*#_`]+", "", text)
    text = " ".join(text.split())

    return text


# =====================================================
# PERSONALITY AND HISTORY
# =====================================================

def _personality_instructions(personality):
    """Describe Anna's speaking style for the selected condition."""

    if personality == "extrovert":
        return (
            "Anna is friendly, warm, and expressive. She joins in readily, "
            "shows interest in the students' ideas, and is comfortable "
            "adding her own thought, while still leaving room for the "
            "students to continue."
        )

    if personality == "introvert":
        return (
            "Anna is calm, thoughtful, and reserved. She speaks plainly "
            "and without fuss, says only what is useful, and does not "
            "push the conversation. When a student speaks to her "
            "directly, she answers clearly and kindly."
        )

    raise ValueError("Personality must be 'introvert' or 'extrovert'.")


def _format_history(conversation_history):
    """Format recent conversation turns as readable context."""

    if not conversation_history:
        return "(No earlier conversation.)"

    # Keep only recent turns so requests do not grow without limit.
    recent_messages = conversation_history[-12:]
    formatted_messages = []

    for message in recent_messages:
        role = message.get("role", "unknown")
        text = str(message.get("content", "")).strip()

        if not text:
            continue

        speaker = "Students" if role == "user" else "Anna"
        formatted_messages.append(f"{speaker}: {text}")

    return "\n".join(formatted_messages) or "(No earlier conversation.)"


# =====================================================
# ADDRESSEE CLASSIFICATION
# =====================================================

# Spellings of Anna's name that speech recognition produces.
_NAME_PATTERN = re.compile(
    r"\b(anna|ana|anne|hanna|hannah|annah|ahna|anja|ann)\b",
    re.IGNORECASE,
)
_ROBOT_PATTERN = re.compile(r"\b(robot|furhat)\b", re.IGNORECASE)


def addressing_cue(conversation_history, text):
    """
    Cheap rule that decides whether the classifier may even be asked.

    Anna can only count as addressed when
    - her name (or "robot"/"Furhat") is in the student's text, or
    - Anna spoke immediately before, so this is a direct reply to her.

    Anything else goes to the personality controller. Returns the reason
    as a string, or "" when there is no cue.
    """

    if _NAME_PATTERN.search(text or ""):
        return "name"

    if _ROBOT_PATTERN.search(text or ""):
        return "robot"

    # A plain reply counts as aimed at Anna only when she just asked
    # something. Otherwise a student's next remark is usually meant for
    # the other students.
    if (
        conversation_history
        and conversation_history[-1].get("role") == "assistant"
        and (conversation_history[-1].get("content") or "")
        .strip()
        .endswith("?")
    ):
        return "reply_to_anna"

    return ""


def classify_turn(conversation_history, current_student_text, personality):
    """
    Decide whether the latest student contribution was directed to Anna.

    Returns a dictionary with the classification, a short reason, and
    a flag showing whether SAIA returned a usable YES or NO.
    """

    # Personality affects whether Anna joins the discussion, not who
    # the student was addressing.
    del personality

    history_text = _format_history(conversation_history)

    system_prompt = """
You are deciding whether a student is talking to a social robot named
Anna during a group discussion between three students and Anna.

Answer only YES or NO to this question:
"Was the student's latest contribution directed to Anna?"

The text comes from a speech recogniser. It does not say which student
is speaking, and it may write the name Anna as "Ana", "Anne" or "Hannah".
The earlier conversation shows when Anna last spoke.

Answer YES when:
- the student uses Anna's name to speak to her, or
- the student clearly speaks to the robot, for example asks whether she
  is a robot, asks why she is quiet, or asks her to do something, or
- Anna spoke just before, and the student is clearly replying to her or
  reacting to what she said.

Answer NO when:
- the student is talking to the other students or to the whole group,
- the student is giving an opinion, thinking aloud, or describing
  the project,
- a question with "you" could just as well be meant for another student,
- the student only mentions Anna without speaking to her.

Examples that should be YES:
- "Anna, what do you think?"
- "Are you a robot?"
- "Why are you so quiet?"
- "Anna, can you suggest an idea for improvement?"

Examples that should be NO:
- "I think our communication was not good."
- "What do you think about the deadline?" (when Anna did not just speak)
- "Did you finish the report?"
- "Anna is just listening to us."

If it is unclear, answer NO.
Output only YES or NO. Do not explain your answer.
"""

    user_prompt = (
        f"Earlier conversation:\n{history_text}\n\n"
        f"Latest student contribution:\n{current_student_text}\n\n"
        "Was this contribution directed to Anna? Answer only YES or NO."
    )

    try:
        result = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=5,
        )

        raw_answer = (
            result.choices[0].message.content or ""
        ).strip()

        first_word = raw_answer.upper().strip(" .!,:;")

        if first_word.startswith("YES"):
            return {
                "addressed_to_robot": True,
                "intent": "directed to Anna",
                "reason": "SAIA classified the contribution as directed to Anna.",
                "classification_ok": True,
            }

        if first_word.startswith("NO"):
            return {
                "addressed_to_robot": False,
                "intent": "not directed to Anna",
                "reason": "SAIA classified the contribution as not directed to Anna.",
                "classification_ok": True,
            }

        print(f"SAIA returned an unusable addressee label: {raw_answer!r}")

    except Exception as error:
        print(f"SAIA addressee classification failed: {error}")

    # If classification fails, let the personality controller make its
    # normal participation decision rather than claiming Anna was addressed.
    return {
        "addressed_to_robot": False,
        "intent": "uncertain",
        "reason": "SAIA did not return a usable YES/NO classification.",
        "classification_ok": False,
    }


# =====================================================
# RESPONSE GENERATION
# =====================================================

def generate_response(
    conversation_history,
    current_student_text,
    personality,
    shape_name=None,
):
    """
    Generate a natural spoken reply as plain text, not JSON.

    shape_name selects the reply length/type (see RESPONSE_SHAPES).
    If it is None, a shape is chosen using the personality's weights.

    Returns an empty string if SAIA fails. The main script will then keep
    Anna silent instead of speaking a repeated generic fallback.
    """

    if shape_name is None:
        shape_name = choose_response_shape(personality)

    shape = RESPONSE_SHAPES[shape_name]
    history_text = _format_history(conversation_history)

    system_prompt = f"""
You are Anna, a social robot taking part in a spoken group discussion.

{TASK_CONTEXT}

{_personality_instructions(personality)}

Your reply will be spoken aloud by a robot, so write the way people talk:
plain words, contractions are fine, no lists, no Markdown, no emojis,
no brackets.

Reply format for this turn:
{shape["instruction"]}

How to write a good reply:
- Pick up one specific idea or detail from the latest student contribution.
- Use simple, everyday words and a conversational level of formality similar to the students.
- Sound like a group member speaking naturally, not like a report or prepared explanation.
- Keep sentences short, with one clear thought in each sentence.
- Add a reaction or thought only when it connects directly to what the students said.
- Use the earlier conversation only when it helps you respond naturally to the latest contribution.
- Do not imitate speech errors, invent experiences, or claim to know what happened in the students' project.
- Do not use generic praise or filler such as "That's a great point" or "Thanks for sharing".
- Do not give orders, assign tasks, or summarize the whole discussion.
- Follow the selected reply format exactly.
- Speak in English.

Return only the words Anna should say.
"""

    user_prompt = (
        f"Earlier conversation:\n{history_text}\n\n"
        f"Latest student contribution:\n{current_student_text}"
    )

    try:
        result = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.8,
            max_tokens=160,
        )

        response = _clean_for_speech(
            result.choices[0].message.content or ""
        )

        if not response:
            print("SAIA returned an empty response.")
            return ""

        return _limit_sentences(response, shape_name)

    except Exception as error:
        print(f"SAIA response generation failed: {error}")
        return ""


def analyze_turn(
    conversation_history,
    current_student_text,
    personality,
    last_shape=None,
):
    """
    Classification and response generation for one student contribution.

    Both run independently and in parallel. A failure in one does not
    replace the other with filler text.

    last_shape is the shape of Anna's previous spoken reply, so the next
    one can be made different. The result includes "response_shape" so the
    experiment script can log it.
    """

    shape_name = choose_response_shape(personality, last_shape)

    cue = addressing_cue(conversation_history, current_student_text)

    with ThreadPoolExecutor(max_workers=2) as executor:
        if cue:
            # Name, "robot", or a direct reply to Anna: let SAIA confirm
            # that the student really meant her.
            classification_future = executor.submit(
                classify_turn,
                conversation_history,
                current_student_text,
                personality,
            )
        else:
            # No cue at all: not addressed. Skips the SAIA call and
            # prevents false positives.
            classification_future = executor.submit(
                lambda: {
                    "addressed_to_robot": False,
                    "intent": "not directed to Anna",
                    "reason": "No name, robot mention or reply to Anna.",
                    "classification_ok": True,
                }
            )

        response_future = executor.submit(
            generate_response,
            conversation_history,
            current_student_text,
            personality,
            shape_name,
        )

        classification = classification_future.result()
        response = response_future.result()

    return {
        **classification,
        "response": response,
        "response_shape": shape_name,
    }