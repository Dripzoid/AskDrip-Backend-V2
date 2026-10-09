import requests

from app.core.config import settings


def generate_embedding(
    text: str
):
    base_url = (settings.DRIPZOID_API_URL or "").rstrip("/")
    response = requests.post(
        f"{base_url}/api/embed",
        json={
            "text": text
        },
        timeout=30
    )

    response.raise_for_status()

    return response.json()[
        "embedding"
    ]
