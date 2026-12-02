from app.services.assistant_service import (
    generate_assistant_response,
    run_fashion_feature_pipeline,
)
from app.services.greeting_service import get_greeting_response, is_greeting  # noqa: F401
from app.services.guard_service import validate_fashion_prompt
from app.services.rag_service import retrieve_context


def _build_outfit_prompt(prompt: str, retrieved_context: str) -> str:
    return f"""
You are AskDrip, a fashion outfit assistant.

Relevant Outfit Knowledge:
{retrieved_context}

User Question:
{prompt}

Answer using only the relevant outfit knowledge.

Outfit Recommendation:
""".strip()


async def generate_outfit_response(prompt: str):
    return await run_fashion_feature_pipeline(
        prompt=prompt,
        kb_route="/outfit",
        prompt_builder=_build_outfit_prompt,
        guard_fn=validate_fashion_prompt,
        rag_fn=retrieve_context,
        assistant_fn=generate_assistant_response,
    )
