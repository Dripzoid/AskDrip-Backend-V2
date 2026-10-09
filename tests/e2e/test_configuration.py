import unittest
from pydantic import ValidationError
from app.core.config import Settings


class TestConfigurationValidation(unittest.TestCase):

    def test_valid_development_settings(self):
        settings = Settings(
            ENVIRONMENT="development",
            SECRET_KEY="default-secret-key-change-in-production",
            AWS_AI_BASE_URL="https://ask-ai.yuvatejasainadh.me",
            AWS_AI_MODEL_NAME="local-model",
            AWS_AI_TIMEOUT=30.0,
            TEMPERATURE=0.4,
            MAX_NEW_TOKENS=60,
        )
        self.assertEqual(settings.ENVIRONMENT, "development")
        self.assertEqual(settings.AWS_AI_MODEL_NAME, "local-model")

    def test_production_rejects_default_secret_key(self):
        with self.assertRaises(ValidationError) as ctx:
            Settings(
                ENVIRONMENT="production",
                SECRET_KEY="default-secret-key-change-in-production",
            )
        self.assertIn("Insecure default SECRET_KEY", str(ctx.exception))

    def test_staging_rejects_default_secret_key(self):
        with self.assertRaises(ValidationError) as ctx:
            Settings(
                ENVIRONMENT="staging",
                SECRET_KEY="default-secret-key-change-in-production",
            )
        self.assertIn("Insecure default SECRET_KEY", str(ctx.exception))

    def test_production_accepts_secure_secret_key(self):
        settings = Settings(
            ENVIRONMENT="production",
            SECRET_KEY="super-secure-production-random-key-12345",
        )
        self.assertEqual(settings.ENVIRONMENT, "production")

    def test_invalid_numeric_thresholds(self):
        with self.assertRaises(ValidationError) as ctx:
            Settings(AWS_AI_TIMEOUT=-5.0)
        self.assertIn("AWS_AI_TIMEOUT must be a positive number", str(ctx.exception))

        with self.assertRaises(ValidationError) as ctx:
            Settings(TEMPERATURE=3.5)
        self.assertIn("TEMPERATURE must be between 0.0 and 2.0", str(ctx.exception))

        with self.assertRaises(ValidationError) as ctx:
            Settings(MAX_NEW_TOKENS=0)
        self.assertIn("MAX_NEW_TOKENS must be a positive integer", str(ctx.exception))

    def test_dripzoid_api_url_configuration(self):
        settings = Settings(DRIPZOID_API_URL="https://drz.yuvatejasainadh.me")
        self.assertEqual(settings.DRIPZOID_API_URL, "https://drz.yuvatejasainadh.me")

        custom_settings = Settings(DRIPZOID_API_URL="https://custom-api.example.com")
        self.assertEqual(custom_settings.DRIPZOID_API_URL, "https://custom-api.example.com")


if __name__ == "__main__":
    unittest.main()
