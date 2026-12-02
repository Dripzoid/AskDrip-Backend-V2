from app.services.assistant_service import (
    generate_assistant_response,
    run_fashion_feature_pipeline,
)
from app.services.greeting_service import get_greeting_response, is_greeting  # noqa: F401
from app.services.guard_service import validate_fashion_prompt
from app.services.rag_service import retrieve_context


def _build_color_prompt(prompt: str, retrieved_context: str) -> str:
    return f"""
Color Knowledge:
{retrieved_context}

Question:
{prompt}

List the colors that pair well with the requested color.

Example:
Black -> White, Grey, Beige

Answer:
""".strip()


async def generate_color_match_response(prompt: str):
    return await run_fashion_feature_pipeline(
        prompt=prompt,
        kb_route="/color",
        prompt_builder=_build_color_prompt,
        guard_fn=validate_fashion_prompt,
        rag_fn=retrieve_context,
        assistant_fn=generate_assistant_response,
    )
