from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "https://dripzoid.yuvatejasainadh.me",
    "https://dripzoid.com",
    "https://www.dripzoid.com",
    "https://askdrip-frontend.onrender.com",
    "https://ask.dripzoid.com",
]


class Settings(BaseSettings):

    # APP
    APP_NAME: str = "AskDrip AI"
    APP_VERSION: str = "2.0.0"
    ENVIRONMENT: str = "development"

    # SECURITY & AUTHENTICATION
    SECRET_KEY: str = "default-secret-key-change-in-production"
    JWT_SECRET: str | None = None
    RATE_LIMIT_REQUESTS: int = 60
    RATE_LIMIT_WINDOW_SECONDS: int = 60
    MAX_PROMPT_LENGTH: int = 2000

    # GROQ LLM SETTINGS (ASKDRIP V2.0)
    GROQ_API_KEY: str | None = None
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_TIMEOUT: float = 30.0

    # LEGACY / V1 AWS AI INFERENCE SERVICE
    AWS_AI_BASE_URL: str = "https://ask-ai.yuvatejasainadh.me"
    AWS_AI_API_KEY: str | None = None
    AWS_AI_MODEL_NAME: str = "local-model"
    AWS_AI_TIMEOUT: float = 30.0

    # NODE BACKEND INTEGRATION
    DRIPZOID_API_URL: str = "https://drz.yuvatejasainadh.me"
    DRIPZOID_INTERNAL_KEY: str | None = None
    DRIPZOID_TIMEOUT: float = 15.0

    # AGENT ORCHESTRATION
    AGENT_MAX_TOOL_ITERATIONS: int = 5
    AGENT_CONFIRMATION_TTL_SECONDS: int = 300
    MAX_CONVERSATION_HISTORY: int = 12
    MAX_CONTEXT_TOKENS: int = 8192
    RESERVED_COMPLETION_TOKENS: int = 512
    MAX_HISTORY_TOKENS: int = 1600
    MAX_ENTITY_CONTEXT_TOKENS: int = 600
    MAX_TOOL_RESULT_TOKENS: int = 1400

    # DATABASE (Optional / Legacy compatibility)
    DATABASE_URL: str | None = None

    # AI MODEL (Legacy metadata)
    MODEL_NAME: str = "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"

    # AI GENERATION SETTINGS
    MAX_NEW_TOKENS: int = 256
    TEMPERATURE: float = 0.4
    TOP_P: float = 0.9
    HF_TOKEN: str | None = None

    # RAG SETTINGS
    TOP_K_RESULTS: int = 3

    # API SETTINGS
    API_V1_PREFIX: str = "/api/v1"
    API_V2_PREFIX: str = "/api/v2"

    # CORS
    ALLOWED_ORIGINS: list[str] = Field(
        default_factory=lambda: list(DEFAULT_ALLOWED_ORIGINS)
    )

    # OPTIONAL LEGACY SUPPORT
    OLLAMA_BASE_URL: str | None = None

    # Pydantic Config
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_environment_settings(self):
        if self.ENVIRONMENT in ("production", "staging"):
            if self.SECRET_KEY == "default-secret-key-change-in-production":
                raise ValueError(
                    f"Insecure default SECRET_KEY detected in '{self.ENVIRONMENT}' environment. "
                    "A secure, unique SECRET_KEY must be configured."
                )

        if self.AWS_AI_TIMEOUT <= 0:
            raise ValueError("AWS_AI_TIMEOUT must be a positive number.")
        if self.GROQ_TIMEOUT <= 0:
            raise ValueError("GROQ_TIMEOUT must be a positive number.")
        if self.DRIPZOID_TIMEOUT <= 0:
            raise ValueError("DRIPZOID_TIMEOUT must be a positive number.")
        if not (0.0 <= self.TEMPERATURE <= 2.0):
            raise ValueError("TEMPERATURE must be between 0.0 and 2.0.")
        if self.MAX_NEW_TOKENS <= 0:
            raise ValueError("MAX_NEW_TOKENS must be a positive integer.")
        if self.AGENT_MAX_TOOL_ITERATIONS <= 0 or self.AGENT_MAX_TOOL_ITERATIONS > 15:
            raise ValueError("AGENT_MAX_TOOL_ITERATIONS must be between 1 and 15.")
        if self.AGENT_CONFIRMATION_TTL_SECONDS <= 0:
            raise ValueError("AGENT_CONFIRMATION_TTL_SECONDS must be a positive integer.")
        if self.RATE_LIMIT_REQUESTS <= 0 or self.RATE_LIMIT_WINDOW_SECONDS <= 0:
            raise ValueError("Rate limit settings must be positive integers.")
        if self.MAX_PROMPT_LENGTH <= 0:
            raise ValueError("MAX_PROMPT_LENGTH must be a positive integer.")
        if (
            self.MAX_CONTEXT_TOKENS <= 0
            or self.RESERVED_COMPLETION_TOKENS <= 0
            or self.RESERVED_COMPLETION_TOKENS >= self.MAX_CONTEXT_TOKENS
        ):
            raise ValueError("Context and completion token budgets must be positive with reserved < max context.")
        if (
            self.MAX_HISTORY_TOKENS <= 0
            or self.MAX_ENTITY_CONTEXT_TOKENS <= 0
            or self.MAX_TOOL_RESULT_TOKENS <= 0
        ):
            raise ValueError("History, entity context, and tool-result token budgets must be positive.")
        return self

    def effective_allowed_origins(self) -> list[str]:
        """Never permit wildcard '*' alongside allow_credentials=True in production/staging."""
        cleaned = [origin.strip().rstrip("/") for origin in self.ALLOWED_ORIGINS if origin and origin.strip()]
        if self.is_production() or "*" in cleaned:
            explicit = [origin for origin in cleaned if origin != "*"]
            return explicit if explicit else list(DEFAULT_ALLOWED_ORIGINS)
        return cleaned or list(DEFAULT_ALLOWED_ORIGINS)

    def is_production(self) -> bool:
        return self.ENVIRONMENT in ("production", "staging")


settings = Settings()
