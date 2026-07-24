from .agent import Agent
from .config import Config
from .message import Message
from .agents_llm import AgentsLLM
from collections.abc import Iterator


class BaseAgent(Agent):
    def __init__(
        self,
        name: str,
        llm: AgentsLLM,
        system_prompt: str | None = None,
        config: Config | None = None,
    ):
        super().__init__(name, llm, system_prompt, config)

    def _build_message_with_context(self, input_text: str) -> list[dict[str, str]]:
        # construct context
        messages: list[dict[str, str]] = []
        # 1. system prompt
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        # 2. history
        for msg in self._histroy:
            messages.append({"role": msg.role, "content": msg.content})

        # 3. user prompt
        messages.append({"role": "user", "content": input_text})
        return messages

    def _save_dialogue_to_history(self, input_text: str, response: str):
        # save dialogue to history
        self.add_message(Message("user", input_text))
        self.add_message(Message("assistant", response))

    def run(self, input_text: str, **kwargs) -> str:

        messages = self._build_message_with_context(input_text)
        response = self.llm.invoke(messages=messages, **kwargs)
        self._save_dialogue_to_history(input_text=input_text, response=response)

        return response

    def stream_run(self, input_text: str, **kwargs) -> Iterator[str]:
        messages = self._build_message_with_context(input_text)
        response_part: list[str] = []
        response = self.llm.stream_invoke(messages=messages, **kwargs)
        for chunk in response:
            response_part.append(chunk)
            yield chunk

        self._save_dialogue_to_history(
            input_text=input_text, response="".join(response_part)
        )
