"""
SAIA addressee classification and response generation for Anna.

These are separate jobs:
1. Decide whether the student was speaking to Anna.
2. Write a natural reply to the student's contribution.

The classifier returns YES or NO instead of JSON. This avoids making
Anna's spoken reply depend on the model returning perfectly formatted JSON.
"""

import os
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


def _personality_instructions(personality):
    """Describe Anna's speaking style for the selected condition."""

    if personality == "extrovert":
        return (
            "Anna is friendly, expressive, and proactive. She may add "
            "a relevant thought or ask a useful follow-up question, "
            "while leaving room for the students."
        )

    if personality == "introvert":
        return (
            "Anna is calm, thoughtful, and reserved. She usually speaks "
            "concisely, but answers clearly when a student addresses her."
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

        speaker = "Student" if role == "user" else "Anna"
        formatted_messages.append(f"{speaker}: {text}")

    return "\n".join(formatted_messages) or "(No earlier conversation.)"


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
You are classifying who a student is speaking to in a group
conversation with a social robot named Anna.

Answer only YES or NO to this question:
"Was the student's latest contribution directed to Anna?"

Use the conversation history to understand the latest contribution.

Answer YES when the student asks Anna a question, makes a request to
Anna, invites Anna to contribute, or comments directly to Anna. The
student does not have to say Anna's name.

Examples that should be YES:
- "What do you think?"
- "Can you suggest another topic?"
- "What do you do in your free time?"
- "Anna, what is your name?"
- "Why are you not answering me?"
- "Don't you have any other words?"

Answer NO when the student is clearly speaking to another student,
making a general statement to the group, or mentioning Anna without
speaking to her.

If the student asks a question and there is no clear sign that it is
for another student, treat it as directed to Anna.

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


def generate_response(conversation_history, current_student_text, personality):
    """
    Generate a natural reply as plain text, not JSON.

    Returns an empty string if SAIA fails. The main script will then keep
    Anna silent instead of speaking a repeated generic fallback.
    """

    history_text = _format_history(conversation_history)

    system_prompt = f"""
You are Anna, a social robot participating in a group discussion with
university students.

{_personality_instructions(personality)}

Respond to the latest student contribution using the earlier
conversation as context.

Keep the reply natural and relevant, usually one or two sentences.
Do not ask a follow-up question every time. Vary your contribution:
sometimes answer a question, sometimes acknowledge an idea, sometimes
add a related thought, and sometimes ask one relevant follow-up question.
Do not repeat the same wording. Do not use Markdown, lists, or emojis.
Do not use a generic fallback such as "Could you tell me a little more
about that?" If the student's meaning is unclear, ask one specific
clarifying question. Return only the words Anna should speak.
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
            temperature=0.7,
            max_tokens=120,
        )

        response = (
            result.choices[0].message.content or ""
        ).strip()

        # Remove accidental quotation marks around the response.
        if len(response) >= 2 and response[0] == response[-1] == '"':
            response = response[1:-1].strip()

        if not response:
            print("SAIA returned an empty response.")
            return ""

        return response

    except Exception as error:
        print(f"SAIA response generation failed: {error}")
        return ""


def analyze_turn(conversation_history, current_student_text, personality):
    """
    Preserve the function interface used by the Furhat controller.

    Classification and response generation run independently and in
    parallel. A failure in one does not replace the other with filler text.
    """

    with ThreadPoolExecutor(max_workers=2) as executor:
        classification_future = executor.submit(
            classify_turn,
            conversation_history,
            current_student_text,
            personality,
        )

        response_future = executor.submit(
            generate_response,
            conversation_history,
            current_student_text,
            personality,
        )

        classification = classification_future.result()
        response = response_future.result()

    return {
        **classification,
        "response": response,
    }