"""Generate Anna's response after the controller approves her turn."""

import os
import random
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


# Read the SAIA key from furhat_folder/.env.
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH)

API_KEY = os.getenv("SAIA_API_KEY")
if not API_KEY:
    raise ValueError(
        "SAIA_API_KEY was not found. Check furhat_folder/.env."
    )

client = OpenAI(
    api_key=API_KEY,
    base_url="https://chat-ai.academiccloud.de/v1",
    timeout=45.0,
)

MODEL = "qwen3-30b-a3b-instruct-2507"


def format_history(history):
    """Format recent conversation messages for the language model."""

    if not history:
        return "(No earlier conversation.)"

    lines = []
    for message in history[-10:]:
        content = str(message.get("content", "")).strip()
        if not content:
            continue

        speaker = (
            "Anna"
            if message.get("role") == "assistant"
            else "Student"
        )
        lines.append(f"{speaker}: {content}")

    return "\n".join(lines) or "(No earlier conversation.)"


def choose_response_style(personality, addressed_to_robot):
    """
    Choose the form of an already-approved contribution.

    This function does not decide whether or when Anna speaks.
    """

    if personality == "introvert":
        if addressed_to_robot:
            styles = [
                "direct_brief_answer",
                "direct_two_sentence_answer",
                "direct_answer_with_question",
            ]
            weights = [0.60, 0.25, 0.15]
        else:
            styles = [
                "group_brief_reflection",
                "group_connection",
                "group_question",
            ]
            weights = [0.60, 0.25, 0.15]

    elif personality == "extrovert":
        if addressed_to_robot:
            styles = [
                "direct_brief_answer",
                "direct_two_sentence_answer",
                "direct_answer_with_question",
            ]
            weights = [0.30, 0.30, 0.40]
        else:
            styles = [
                "group_brief_reflection",
                "group_connection",
                "group_question",
            ]
            weights = [0.25, 0.35, 0.40]

    else:
        raise ValueError(
            "Personality must be 'introvert' or 'extrovert'."
        )

    return random.choices(styles, weights=weights, k=1)[0]


def personality_instruction(personality):
    """Describe the selected interaction condition."""

    if personality == "introvert":
        return (
            "This session uses the introverted participation style. "
            "Sound calm, warm, thoughtful, and reserved. Prefer concise "
            "contributions. Ask follow-up questions less often and leave "
            "space for students."
        )

    if personality == "extrovert":
        return (
            "This session uses the extroverted participation style. "
            "Sound warm, expressive, confident, and engaged. Connect "
            "students' ideas and offer a brief opinion when relevant. "
            "Ask relevant follow-up questions more often, but not every time."
        )

    raise ValueError(
        "Personality must be 'introvert' or 'extrovert'."
    )


def style_instruction(style):
    """Turn the selected response format into a clear instruction."""

    instructions = {
        "direct_brief_answer": (
            "Answer the direct question or request in one concise sentence. "
            "Do not add a follow-up question."
        ),
        "direct_two_sentence_answer": (
            "Answer the direct question or request in no more than two "
            "concise sentences. Do not add a follow-up question."
        ),
        "direct_answer_with_question": (
            "First answer the actual question or request. Then ask at most "
            "one short, relevant follow-up question."
        ),
        "group_brief_reflection": (
            "Make one brief, relevant reflection to the group. Do not ask "
            "a question."
        ),
        "group_connection": (
            "Briefly connect ideas that students have actually mentioned. "
            "Use no more than two concise sentences. Do not add a question."
        ),
        "group_question": (
            "Make one brief, relevant contribution and ask the group at "
            "most one specific question that helps their discussion continue."
        ),
    }

    return instructions.get(style, instructions["group_brief_reflection"])


def generate_response(
    conversation_history,
    current_student_text,
    personality,
    response_style,
):
    """
    Generate Anna's words for a turn already approved by the controller.

    This function never decides when Anna speaks.
    """

    current_student_text = (current_student_text or "").strip()
    if not current_student_text:
        return ""

    prompt = f"""
You are Anna, a social robot participating in a student group discussion
about a Sprint Retrospective: what went well, what did not go well, and
ideas for improvement.

{personality_instruction(personality)}

The controller has already decided that you may speak.
The selected response format is:
{style_instruction(response_style)}

Rules:
- Respond to the latest contribution and the discussion context.
- Do not invent events, student identities, or facts.
- Do not introduce an unrelated topic.
- Keep the response concise and follow the selected format.
- Ask no more than one question, and only when the selected format calls
  for one.
- If asked about your personality, describe the participation style used
  in this session. Do not claim to have a human personality.
- Return only the words Anna should say.
"""

    user_message = (
        f"Recent conversation:\n{format_history(conversation_history)}\n\n"
        f"Latest completed contribution:\n{current_student_text}"
    )

    try:
        result = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.3,
            max_tokens=100,
        )

        response = (
            result.choices[0].message.content or ""
        ).strip()

        if (
            len(response) >= 2
            and response[0] == response[-1]
            and response[0] in {"\"", "'"}
        ):
            response = response[1:-1].strip()

        return response

    except Exception as error:
        print(f"SAIA response generation failed: {error}")
        return ""