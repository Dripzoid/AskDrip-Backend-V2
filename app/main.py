from contextlib import asynccontextmanager
import logging
import re
import uuid

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.routes.chat import router as chat_router
from app.api.v1.routes.color import router as color_router
from app.api.v1.routes.health import router as health_router
from app.api.v1.routes.outfit import router as outfit_router
from app.api.v1.routes.recommendation import router as recommendation_router
from app.api.v2.routes.agent import router as agent_v2_router
from app.core.config import settings
from app.core.logging import configure_logging, request_id_ctx
from app.integrations.dripzoid_client import dripzoid_client
from app.integrations.groq_client import groq_client
from app.startup.load_embeddings import initialize_embeddings_async

configure_logging()
logger = logging.getLogger(__name__)

_SAFE_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s v%s (%s)", settings.APP_NAME, settings.APP_VERSION, settings.ENVIRONMENT)
    await dripzoid_client.startup()
    await groq_client.startup()
    await initialize_embeddings_async()
    logger.info("AskDrip Ready")

    yield

    logger.info("Shutting Down AskDrip...")
    await groq_client.shutdown()
    await dripzoid_client.shutdown()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.effective_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Requested-With", "Accept", "X-Request-ID"],
    max_age=86400,
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    raw_req_id = request.headers.get("x-request-id")
    req_id = (
        raw_req_id
        if isinstance(raw_req_id, str) and _SAFE_REQUEST_ID_RE.fullmatch(raw_req_id)
        else uuid.uuid4().hex[:12]
    )
    request.state.request_id = req_id
    token = request_id_ctx.set(req_id)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response
    finally:
        request_id_ctx.reset(token)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    req_id = getattr(request.state, "request_id", None)
    token = request_id_ctx.set(req_id) if isinstance(req_id, str) and req_id else None
    try:
        logger.error("Unhandled error path=%s error=%s", request.url.path, type(exc).__name__)
    finally:
        if token is not None:
            request_id_ctx.reset(token)

    headers = {"X-Request-ID": req_id} if isinstance(req_id, str) and req_id else None
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "message": "An unexpected internal error occurred.",
        },
        headers=headers,
    )


# V1 ROUTES (Preserved for compatibility)
app.include_router(health_router, prefix=settings.API_V1_PREFIX)
app.include_router(chat_router, prefix=settings.API_V1_PREFIX)
app.include_router(outfit_router, prefix=settings.API_V1_PREFIX)
app.include_router(color_router, prefix=settings.API_V1_PREFIX)
app.include_router(recommendation_router, prefix=settings.API_V1_PREFIX)

# V2 GROQ AGENT ROUTES
app.include_router(agent_v2_router, prefix=settings.API_V2_PREFIX)


@app.get("/")
def root():
    return {
        "message": "AskDrip SDK Running",
        "version": settings.APP_VERSION,
    }
