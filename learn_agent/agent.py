from abc import ABC, abstractmethod
from .message import Message
from .config import Config
from .agents_llm import AgentsLLM


class Agent(ABC):
    def __init__(
        self,
        name: str,
        llm: AgentsLLM,
        system_prompt: str | None = None,
        config: Config | None = None,
    ):
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self.config = config or Config()
        self._histroy: list[Message] = []

    @abstractmethod
    def run(self, input_text: str, **kwargs) -> str:
        pass

    def add_message(self, msg: Message):
        self._histroy.append(msg)

    def clear_history(self):
        self._histroy.clear()

    def get_history(self) -> list[Message]:
        return self._histroy.copy()

    def _save_dialogue_to_history(self, input_text: str, response: str):
        # save dialogue to history
        self.add_message(Message("user", input_text))
        self.add_message(Message("assistant", response))

    def __str__(self) -> str:
        return f"BaseAgent(name={self.name}, provider={self.llm.provider})"
