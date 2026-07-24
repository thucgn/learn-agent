from __future__ import annotations

"""config of llm and system"""

import os
from pydantic import BaseModel
from typing import Any


class Config(BaseModel):
    # for llm
    default_model: str = "deepseek-v4-pro"
    default_provider: str = "deepseek"
    temperature: float = 0.7
    max_tokens: int | None = None
    max_completion_tokens: int | None = None

    # system config
    debug: bool = False
    log_level: str = "INFO"

    # others
    max_history_length: int = 100

    @classmethod
    def from_env(cls) -> Config:
        return cls(
            temperature=float(os.getenv("TEMPERATURE", "0.7")),
            max_tokens=int(
                os.getenv("max_tokens") if os.getenv("max_tokens") else None,
            ),
            max_completion_tokens=int(
                (
                    os.getenv("max_completion_tokens")
                    if os.getenv("max_completion_tokens")
                    else None
                ),
            ),
            debug=os.getenv("DEBUG", "false").lower() == "true",
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()
