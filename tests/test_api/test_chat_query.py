from fastapi.testclient import TestClient

from app.api.main import app


client = TestClient(app)


def test_chat_query_returns_read_only_context_response():
    response = client.post(
        "/api/chat/query",
        json={"query": "Dame los niveles de NDX"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["query"] == "Dame los niveles de NDX"
    assert "Niveles Calculados para NDX" in data["response"]
