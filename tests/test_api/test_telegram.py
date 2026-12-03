import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import main as api_main
from app.notifications import telegram_service


client = TestClient(api_main.app)


def test_telegram_endpoint_forwards_markdown_and_reports_sent_count(monkeypatch):
    received = {}

    def fake_send(markdown):
        received["markdown"] = markdown
        return 2

    monkeypatch.setattr(api_main, "send_telegram_message", fake_send)

    response = client.post(
        "/api/telegram/send",
        json={"markdown": "## Briefing\n\nNiveles clave"},
    )

    assert response.status_code == 200
    assert response.json() == {"status": "sent", "messages_sent": 2}
    assert received["markdown"] == "## Briefing\n\nNiveles clave"


def test_telegram_endpoint_returns_clear_error_when_credentials_are_missing(monkeypatch):
    def missing_credentials(_markdown):
        raise telegram_service.TelegramConfigurationError(
            "Falta configurar TELEGRAM_BOT_TOKEN en el archivo .env de la raíz del proyecto."
        )

    monkeypatch.setattr(api_main, "send_telegram_message", missing_credentials)

    response = client.post("/api/telegram/send", json={"markdown": "## Briefing"})

    assert response.status_code == 503
    assert "TELEGRAM_BOT_TOKEN" in response.json()["detail"]


def test_telegram_service_sends_long_markdown_in_order(monkeypatch):
    monkeypatch.setattr(telegram_service, "load_dotenv", lambda *_args, **_kwargs: None)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "test-chat")
    sent = []

    def handle_request(request):
        sent.append(request)
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handle_request)
    real_client = httpx.Client
    monkeypatch.setattr(
        telegram_service.httpx,
        "Client",
        lambda **kwargs: real_client(transport=transport, **kwargs),
    )
    markdown = "A" * 3999 + "\n" + "B" * 10

    count = telegram_service.send_telegram_message(markdown)

    assert count == 2
    assert len(sent) == 2
    parts = [json.loads(request.content)["text"] for request in sent]
    assert parts == ["A" * 3999 + "\n", "B" * 10]
    assert "".join(parts) == markdown


def test_telegram_service_fails_clearly_without_configuration(monkeypatch):
    monkeypatch.setattr(telegram_service, "load_dotenv", lambda *_args, **_kwargs: None)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)

    with pytest.raises(
        telegram_service.TelegramConfigurationError,
        match="TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID",
    ):
        telegram_service.send_telegram_message("## Briefing")


def test_telegram_settings_update_preserves_unrelated_env_entries(
    monkeypatch,
    tmp_path,
):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "# local settings\nOTHER_SETTING=keep\n"
        "TELEGRAM_BOT_TOKEN=old-token\nTELEGRAM_CHAT_ID=old-chat\n",
        encoding="utf-8",
    )

    telegram_service.save_telegram_credentials(
        "new:token",
        "@new-chat",
        env_path=env_path,
    )

    from dotenv import dotenv_values

    values = dotenv_values(env_path)
    assert values["OTHER_SETTING"] == "keep"
    assert values["TELEGRAM_BOT_TOKEN"] == "new:token"
    assert values["TELEGRAM_CHAT_ID"] == "@new-chat"
    assert env_path.read_text(encoding="utf-8").count("TELEGRAM_BOT_TOKEN=") == 1


def test_telegram_settings_endpoint_saves_without_echoing_credentials(monkeypatch):
    received = {}

    def fake_save(token, chat_id):
        received.update(token=token, chat_id=chat_id)

    monkeypatch.setattr(api_main, "save_telegram_credentials", fake_save)
    local_client = TestClient(
        api_main.app,
        client=("127.0.0.1", 50000),
    )

    response = local_client.post(
        "/api/settings/telegram",
        json={"token": "private-token", "chat_id": "private-chat"},
    )

    assert response.status_code == 200
    assert response.json() == {"status": "saved", "configured": True}
    assert "private-token" not in response.text
    assert "private-chat" not in response.text
    assert received == {"token": "private-token", "chat_id": "private-chat"}


def test_telegram_settings_endpoint_rejects_non_local_client(monkeypatch):
    save_called = False

    def fake_save(_token, _chat_id):
        nonlocal save_called
        save_called = True

    monkeypatch.setattr(api_main, "save_telegram_credentials", fake_save)

    response = client.post(
        "/api/settings/telegram",
        json={"token": "private-token", "chat_id": "private-chat"},
    )

    assert response.status_code == 403
    assert save_called is False


def test_telegram_settings_endpoint_rejects_cross_origin_request(monkeypatch):
    save_called = False

    def fake_save(_token, _chat_id):
        nonlocal save_called
        save_called = True

    monkeypatch.setattr(api_main, "save_telegram_credentials", fake_save)
    local_client = TestClient(
        api_main.app,
        client=("127.0.0.1", 50000),
    )

    response = local_client.post(
        "/api/settings/telegram",
        headers={"Origin": "https://example.invalid"},
        json={"token": "private-token", "chat_id": "private-chat"},
    )

    assert response.status_code == 403
    assert save_called is False
