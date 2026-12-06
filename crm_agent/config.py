import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "local")
    llm_model: str = os.getenv("LLM_MODEL", "crm-qwen2.5-7b-lora")
    mcp_server_cmd: str = os.getenv("MCP_SERVER_CMD", "python -m mcp_server.server")
    refund_auto_approve_cents: int = int(os.getenv("REFUND_AUTO_APPROVE_LIMIT", "200")) * 100
    max_steps: int = int(os.getenv("AGENT_MAX_STEPS", "12"))
    max_reflections: int = int(os.getenv("AGENT_MAX_REFLECTIONS", "2"))
    tool_schema_variant: str = os.getenv("TOOL_SCHEMA_VARIANT", "rewritten")


settings = Settings()
