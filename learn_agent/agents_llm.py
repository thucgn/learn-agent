import logging
import os
from typing import Literal
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from .perf import timer

logger = logging.getLogger(__name__)

LLM_API_KEY_ENV: str = "LLM_API_KEY"
LLM_MODEL_ID_ENV: str = "LLM_MODEL_ID"
LLM_BASE_URL_ENV: str = "LLM_BASE_URL"
LLM_TIMEOUT_ENV: str = "LLM_TIMEOUT"
DEFAULT_LLM_TIME_OUT: int = 30

load_dotenv()

SUPPORTED_PROVIDERS = Literal["auto", "openai", "deepseek"]


class AgentsLLM:
    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        # provider: SUPPORTED_PROVIDERS | None = None,
        # temperature: float = 0.7,
        # max_tokens: int | None = None,
        timeout: int | None = None,
        # **kwargs,
    ):
        self.model = model or os.getenv(LLM_MODEL_ID_ENV)
        # self.temperature = temperature
        # self.max_tokens = max_tokens
        # self.kwargs = kwargs
        self.api_key = api_key or os.getenv(LLM_API_KEY_ENV)
        self.base_url = base_url or os.getenv(LLM_BASE_URL_ENV)
        self.timeout = timeout or int(os.getenv(LLM_TIMEOUT_ENV, DEFAULT_LLM_TIME_OUT))

        if not all([self.model, self.api_key, self.base_url]):
            raise ValueError("model、apikey or baseurl error. Please check .env file")

        self.client = OpenAI(
            api_key=self.api_key, base_url=self.base_url, timeout=self.timeout
        )

    # @timer
    def think(
        self, messages: list[ChatCompletionMessageParam], temperature: float = 0
    ) -> str | None:
        logging.info(f"calling {self.model} model...")
        try:
            responses = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=True,
            )

            logging.info("calling llm succeed!")
            collected_content: list[str] = []
            for chunk in responses:
                content = chunk.choices[0].delta.content
                if content:
                    # print(content, end="", flush=True)
                    collected_content.append(content)

            # print()
            return "".join(collected_content)

        except Exception as e:
            logging.error(f"llm failed!: {e}")
            return None


if __name__ == "__main__":
    from . import log_config  # noqa: F401

    try:
        llm_client = AgentsLLM()
        promots: list[ChatCompletionMessageParam] = [
            {
                "role": "system",
                "content": "You are a helpfull assistant that writes Python Code.",
            },
            {"role": "user", "content": "写一个快速排序算法"},
        ]

        response = llm_client.think(promots)
        if response:
            print("\n\n === 完整模型影响 ===")
            print(response)

    except Exception as e:
        print(e)
