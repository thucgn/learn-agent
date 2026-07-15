import logging
import os
from typing import List, Optional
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


class AgentsLLM:
    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[int] = None,
    ):
        model_id = model or os.getenv(LLM_MODEL_ID_ENV)
        api_key = api_key or os.getenv(LLM_API_KEY_ENV)
        base_url = base_url or os.getenv(LLM_BASE_URL_ENV)
        timeout = timeout or int(os.getenv(LLM_TIMEOUT_ENV, DEFAULT_LLM_TIME_OUT))

        if not all([model_id, api_key, base_url]):
            raise ValueError(
                "Model id、apikey or baseurl error. Please check .env file"
            )
        self.model = model_id or "deepseek-v4-flash"
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    # @timer
    def think(
        self, messages: List[ChatCompletionMessageParam], temperature: float = 0
    ) -> Optional[str]:
        logging.info(f"calling {self.model} model...")
        try:
            responses = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=True,
            )

            logging.info("calling llm succeed!")
            collected_content: List[str] = []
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
        promots: List[ChatCompletionMessageParam] = [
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
