import logging
import os
from typing import Literal
from collections.abc import Iterator
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat.chat_completion import ChatCompletion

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
        provider: SUPPORTED_PROVIDERS | None = None,
        temperature: float = 0.7,
        max_completion_tokens: int | None = None,
        max_tokens: int | None = None,
        timeout: int | None = None,
        **kwargs,
    ):
        self.model = model or os.getenv(LLM_MODEL_ID_ENV)
        self.temperature = temperature
        self.max_completion_tokens = max_completion_tokens
        self.max_tokens = max_tokens
        self.kwargs = kwargs
        self.timeout = timeout or int(os.getenv(LLM_TIMEOUT_ENV, DEFAULT_LLM_TIME_OUT))

        self.provider = provider or self._detect_provider(base_url)

        self.api_key, self.base_url = self._resolve_credentials(
            self.provider, api_key, base_url
        )

        if not self.model:
            self.model = self._get_default_model()

        if not self.api_key or not self.base_url:
            raise ValueError("apikey or baseurl error. Please check .env file")

        self._client = self._create_client()

        logger.info(
            f"provider: {self.provider}, model: {self.model}, temperature: {self.temperature}, max_tokens: {self.max_tokens}"
        )

    def _create_client(self) -> OpenAI:
        return OpenAI(
            api_key=self.api_key, base_url=self.base_url, timeout=self.timeout
        )

    def _detect_provider(self, base_url: str | None) -> SUPPORTED_PROVIDERS:
        """
        priority: env vars > base_url
        """

        # 1. env vars
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        if os.getenv("DEEPSEEK_API_KEY"):
            return "deepseek"

        # 2. base_url
        real_base_url = base_url or os.getenv(LLM_BASE_URL_ENV)
        if real_base_url:
            lc_real_base_url = real_base_url.lower()
            if "api.openai.com" in lc_real_base_url:
                return "openai"
            if "api.deepseek.com" in lc_real_base_url:
                return "deepseek"

        return "auto"

    def _resolve_credentials(
        self,
        provider: SUPPORTED_PROVIDERS | None,
        api_key: str | None,
        base_url: str | None,
    ) -> tuple[str, str]:
        if provider == "openai":
            real_api_key = (
                api_key or os.getenv("OPENAI_API_KEY") or os.getenv(LLM_API_KEY_ENV)
            )
            real_base_url = (
                base_url or os.getenv(LLM_BASE_URL_ENV) or "https://api.openai.com/v1"
            )
        elif provider == "deepseek":
            real_api_key = (
                api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv(LLM_API_KEY_ENV)
            )
            real_base_url = (
                base_url or os.getenv(LLM_BASE_URL_ENV) or "https://api.deepseek.com"
            )
        else:
            real_api_key = api_key or os.getenv(LLM_API_KEY_ENV)
            real_base_url = base_url or os.getenv(LLM_BASE_URL_ENV)

        return real_api_key, real_base_url

    def _get_default_model(self) -> str:
        if self.provider == "openai":
            return "gpt-5.5"
        if self.provider == "deepseek":
            return "deepseek-v4-flash"

        # detemine by base_url
        lc_base_url = self.base_url.lower()
        if "openai" in lc_base_url:
            return "gpt-5.5"
        if "deepseek" in lc_base_url:
            return "deepseek-v4-flash"
        # default model
        return "deepseek-v4-flash"

    # @timer
    def stream_invoke(self, messages: list[dict[str, str]], **kwargs) -> Iterator[str]:
        """
        stream mode
        """

        logging.debug(f"calling {self.model} model...")
        try:
            responses = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=kwargs.get("temperature", self.temperature),
                max_completion_tokens=kwargs.get(
                    "max_completion_tokens", self.max_completion_tokens
                ),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                stream=True,
                **{
                    k: v
                    for k, v in kwargs.items()
                    if k not in ["temperature", "max_completion_tokens"]
                },
            )

            logging.debug("calling llm succeed!")
            # collected_content: list[str] = []
            for chunk in responses:
                content = chunk.choices[0].delta.content
                if content:
                    # print(content, end="", flush=True)
                    yield content
                    # collected_content.append(content)

            # print()
            # return "".join(collected_content)

        except Exception as e:
            logging.error(f"llm failed!: {e}")
            raise RuntimeError("Calling AgentsLLM failed!")

    stream_think = stream_invoke  # alias

    def invoke(self, messages: list[dict[str, str]], **kwargs) -> str:
        """
        non-stream mode
        """
        try:
            response: ChatCompletion = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=kwargs.get("temperature", self.temperature),
                max_completion_tokens=kwargs.get(
                    "max_completion_tokens", self.max_completion_tokens
                ),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                stream=False,
                **{
                    k: v
                    for k, v in kwargs.items()
                    if k not in ["temperature", "max_completion_tokens"]
                },
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError("Calling AgentsLLM failed!")

    think = invoke  # alias


if __name__ == "__main__":
    from . import log_config  # noqa: F401

    try:
        llm_client = AgentsLLM()
        promots: list[dict[str, str]] = [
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
