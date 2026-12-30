"""Application configuration and paths."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

MODEL = os.getenv("LACUNA_MODEL", "openai/gpt-oss-120b")
API_KEY = os.getenv("GROQ_API_KEY")
WORKSPACE = PROJECT_ROOT / "workspace"
MEMORY_FILE = PROJECT_ROOT / "memory.md"
DATABASE_FILE = PROJECT_ROOT / "lacuna.db"
TOOL_TIMEOUT_SECONDS = int(os.getenv("LACUNA_TOOL_TIMEOUT_SECONDS", "30"))

MCP_SERVERS = {
    "time": ("uvx", ["mcp-server-time"]),
    "fetch": ("uvx", ["mcp-server-fetch"]),
}

def validate_config() -> None:
    if not API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to the project .env file."
        )
    if TOOL_TIMEOUT_SECONDS <= 0:
        raise RuntimeError("LACUNA_TOOL_TIMEOUT_SECONDS must be positive.")
