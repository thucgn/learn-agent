from typing import Literal, Any
from pydantic import BaseModel
from datetime import datetime

SUPPORTED_MESSAGE_ROLE = Literal["user", "assistant", "system", "tool"]


class Message(BaseModel):
    role: SUPPORTED_MESSAGE_ROLE
    content: str
    timestamp: datetime | None = None
    metadata: dict[str, Any] | None = None

    def __init__(self, role: SUPPORTED_MESSAGE_ROLE, content: str, **kwargs):
        super().__init__(
            role=role,
            content=content,
            timestamp=kwargs.get("timestamp", datetime.now()),
            metadata=kwargs.get("metadata", {}),
        )

    def to_dict(self) -> dict[str, str]:
        """
        To OpenAI format dictionary
        """
        return {"role": self.role, "content": self.content}

    def __str__(self):
        return f"[{self.role}] {self.content}"
