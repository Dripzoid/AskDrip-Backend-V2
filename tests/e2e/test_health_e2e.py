import unittest
import httpx
from app.main import app


class TestHealthE2E(unittest.IsolatedAsyncioTestCase):

    async def test_root_endpoint_e2e(self):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data.get("message"), "AskDrip SDK Running")

    async def test_health_check_endpoint_e2e(self):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/v1/health")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertTrue(data.get("success"))
            self.assertEqual(data.get("route"), "/api/v1/health/")
            self.assertEqual(data.get("data", {}).get("status"), "healthy")
            self.assertEqual(data.get("data", {}).get("service"), "AskDrip")


if __name__ == "__main__":
    unittest.main()
