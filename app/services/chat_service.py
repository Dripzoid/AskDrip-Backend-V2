from app.services.assistant_service import (
    generate_assistant_response,
    run_fashion_feature_pipeline,
)
from app.services.greeting_service import get_greeting_response, is_greeting  # noqa: F401
from app.services.guard_service import validate_fashion_prompt
from app.services.rag_service import retrieve_context


def _build_chat_prompt(prompt: str, retrieved_context: str) -> str:
    return f"""
You are AskDrip, a fashion assistant.

Relevant Fashion Knowledge:
{retrieved_context}

User Question:
{prompt}

Answer the user's question using the relevant fashion knowledge above.

Guidelines:
- Focus on fashion, styling, outfits, colors, trends, and clothing advice.
- Use the fashion knowledge when relevant.
- Keep responses concise and conversational.
- Do not invent fashion facts that are not supported by the knowledge.
- Answer in 2-4 sentences.

Answer:
""".strip()


async def generate_chat_response(prompt: str):
    return await run_fashion_feature_pipeline(
        prompt=prompt,
        kb_route="/chat",
        prompt_builder=_build_chat_prompt,
        guard_fn=validate_fashion_prompt,
        rag_fn=retrieve_context,
        assistant_fn=generate_assistant_response,
        rejection_message=(
            "I focus mainly on fashion, streetwear, styling, outfits, "
            "and Dripzoid products."
        ),
    )
