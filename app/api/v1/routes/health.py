from time import time

from fastapi import APIRouter

from app.core.config import settings
from app.core.embedding_cache import cache
from app.utils.response import error_response, success_response

router = APIRouter(
    prefix="/health",
    tags=["Health"],
)


@router.get("")
def health_check():
    start_time = time()

    try:
        kb_route_counts: dict[str, int] = {}
        total_kb_vectors = 0

        for route, entry in cache.kb_vectors.items():
            if isinstance(entry, dict):
                count = len(entry.get("texts") or [])
            else:
                count = 0
            kb_route_counts[route] = count
            total_kb_vectors += count

        kb_loaded = total_kb_vectors > 0
        products_loaded = len(cache.products) > 0

        return success_response(
            message="Health check successful",
            route="/api/v1/health/",
            start_time=start_time,
            data={
                "status": "healthy",
                "service": "AskDrip",
                "app_name": settings.APP_NAME,
                "version": settings.APP_VERSION,
                "environment": settings.ENVIRONMENT,
                "product_vectors": {
                    "loaded": products_loaded,
                    "count": len(cache.products),
                },
                "knowledge_bases": {
                    "loaded": kb_loaded,
                    "routes": list(cache.kb_vectors.keys()),
                    "count": total_kb_vectors,
                    "route_counts": kb_route_counts,
                },
                "capabilities": {
                    "groq_configured": bool(settings.GROQ_API_KEY),
                    "groq_model": settings.GROQ_MODEL,
                    "jwt_auth_configured": bool(settings.JWT_SECRET),
                    "dripzoid_internal_key_configured": bool(settings.DRIPZOID_INTERNAL_KEY),
                },
            },
        )
    except Exception:
        return error_response(
            message="Health check failed",
            route="/api/v1/health/",
        )
