from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    # APP
    APP_NAME: str = "AskDrip AI"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"

    # SECURITY
    SECRET_KEY: str = "default-secret-key-change-in-production"

    # AWS AI INFERENCE SERVICE
    AWS_AI_BASE_URL: str = "https://ask-ai.yuvatejasainadh.me"
    AWS_AI_API_KEY: str | None = None
    AWS_AI_MODEL_NAME: str = "local-model"
    AWS_AI_TIMEOUT: float = 30.0

    # NODE BACKEND INTEGRATION
    DRIPZOID_API_URL: str = "https://drz.yuvatejasainadh.me"
    DRIPZOID_INTERNAL_KEY: str | None = None

    # DATABASE (Optional / Backend compatibility)
    DATABASE_URL: str | None = None

    # AI MODEL
    MODEL_NAME: str = (
        "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
    )

    # AI GENERATION SETTINGS
    MAX_NEW_TOKENS: int = 60
    TEMPERATURE: float = 0.4
    TOP_P: float = 0.9
    HF_TOKEN: str | None = None

    # RAG SETTINGS
    TOP_K_RESULTS: int = 2

    # API SETTINGS
    API_V1_PREFIX: str = "/api/v1"

    # CORS
    ALLOWED_ORIGINS: list[str] = ["*"]

    # OPTIONAL LEGACY SUPPORT
    OLLAMA_BASE_URL: str | None = None

    # Pydantic Config
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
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
        if not (0.0 <= self.TEMPERATURE <= 2.0):
            raise ValueError("TEMPERATURE must be between 0.0 and 2.0.")
        if self.MAX_NEW_TOKENS <= 0:
            raise ValueError("MAX_NEW_TOKENS must be a positive integer.")
        return self


settings = Settings()