"""Telegram Bot API delivery for generated briefing Markdown."""

import json
import os
import re
import tempfile
from pathlib import Path

import httpx
from dotenv import load_dotenv


TELEGRAM_MAX_MESSAGE_LENGTH = 4000
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class TelegramConfigurationError(RuntimeError):
    """Raised when Telegram credentials are missing from the environment."""


class TelegramDeliveryError(RuntimeError):
    """Raised when Telegram rejects a message or cannot be reached."""


class TelegramSettingsError(RuntimeError):
    """Raised when local Telegram settings cannot be saved safely."""


def save_telegram_credentials(
    token: str,
    chat_id: str,
    *,
    env_path: Path | None = None,
) -> None:
    """Persist Telegram credentials without changing unrelated .env entries."""
    values = {
        "TELEGRAM_BOT_TOKEN": token.strip(),
        "TELEGRAM_CHAT_ID": chat_id.strip(),
    }
    if any(not value or "\n" in value or "\r" in value for value in values.values()):
        raise ValueError("El token y el chat ID son obligatorios y deben ocupar una línea.")

    target = env_path or PROJECT_ROOT / ".env"
    try:
        original = target.read_text(encoding="utf-8-sig") if target.exists() else ""
        newline = "\r\n" if "\r\n" in original else "\n"
        lines = original.splitlines()
        updated: list[str] = []
        written: set[str] = set()
        for line in lines:
            match = re.match(
                r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=",
                line,
            )
            key = match.group(1) if match else None
            if key not in values:
                updated.append(line)
            elif key not in written:
                updated.append(f"{key}={json.dumps(values[key])}")
                written.add(key)

        updated.extend(
            f"{key}={json.dumps(value)}"
            for key, value in values.items()
            if key not in written
        )
        content = newline.join(updated) + newline
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=target.parent,
                prefix=".env-",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = temporary.name
                temporary.write(content)
            os.replace(temporary_path, target)
        finally:
            if temporary_path and os.path.exists(temporary_path):
                os.unlink(temporary_path)
    except OSError as exc:
        raise TelegramSettingsError(
            "No se pudo guardar la configuración de Telegram en el .env local."
        ) from exc

    os.environ.update(values)


def _get_telegram_credentials() -> tuple[str, str]:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    missing = [
        key
        for key, value in (
            ("TELEGRAM_BOT_TOKEN", token),
            ("TELEGRAM_CHAT_ID", chat_id),
        )
        if not value
    ]
    if missing:
        missing_vars = ", ".join(missing)
        raise TelegramConfigurationError(
            f"Falta configurar {missing_vars} en el archivo .env de la raíz del proyecto."
        )
    return token, chat_id


def _split_message(message: str) -> list[str]:
    parts = []
    remaining = message
    while len(remaining) > TELEGRAM_MAX_MESSAGE_LENGTH:
        newline_index = remaining.rfind("\n", 0, TELEGRAM_MAX_MESSAGE_LENGTH + 1)
        split_at = newline_index + 1 if newline_index >= 0 else TELEGRAM_MAX_MESSAGE_LENGTH
        parts.append(remaining[:split_at])
        remaining = remaining[split_at:]
    if remaining:
        parts.append(remaining)
    return parts


def _send_part(
    client: httpx.Client,
    url: str,
    chat_id: str,
    message: str,
    token: str,
) -> None:
    try:
        response = client.post(url, json={"chat_id": chat_id, "text": message})
    except httpx.HTTPError as exc:
        raise TelegramDeliveryError(
            f"No se pudo conectar con Telegram ({type(exc).__name__})."
        ) from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise TelegramDeliveryError(
            f"Telegram devolvió una respuesta no válida (HTTP {response.status_code})."
        ) from exc

    if not isinstance(payload, dict) or response.is_error or payload.get("ok") is not True:
        description = (
            payload.get("description", "Telegram rechazó el mensaje.")
            if isinstance(payload, dict)
            else "Telegram devolvió una respuesta no válida."
        )
        safe_description = str(description).replace(token, "[token oculto]")
        raise TelegramDeliveryError(
            f"Telegram rechazó el envío (HTTP {response.status_code}): {safe_description}"
        )


def send_telegram_message(markdown: str) -> int:
    """Send Markdown verbatim to Telegram, splitting long reports as needed."""
    if not markdown.strip():
        raise ValueError("El contenido Markdown está vacío.")

    token, chat_id = _get_telegram_credentials()
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    parts = _split_message(markdown)

    with httpx.Client(timeout=10.0) as client:
        for index, part in enumerate(parts):
            try:
                _send_part(client, url, chat_id, part, token)
            except TelegramDeliveryError as exc:
                if index:
                    raise TelegramDeliveryError(
                        f"El envío se detuvo en el mensaje {index + 1} de {len(parts)}; "
                        f"ya se enviaron {index}. {exc}"
                    ) from exc
                raise

    return len(parts)
