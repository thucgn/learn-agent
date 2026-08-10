from __future__ import annotations
from .agents_llm import AgentsLLM
from enum import Enum
from typing import Any
from .base_agent import BaseAgent
from .config import Config

import logging

logger = logging.getLogger(__name__)


class Memory:
    class RecordType(Enum):
        EXECUTION = 1
        REFLECTION = 2

    def __init__(self):
        self.records: list[dict[str, Any]] = []

    def add_record(self, record_type: Memory.RecordType, content: str):
        record = {"type": record_type, "content": content}
        self.records.append(record)
        print(f"📝 add one {record_type.name} record")

    def get_last_execution(self) -> str | None:
        for record in reversed(self.records):
            if record["type"] == self.RecordType.EXECUTION:
                return record["content"]

        return None

    def get_trajectory(self) -> str:
        trajectorys: list[str] = []
        for record in self.records:
            if record["type"] == self.RecordType.EXECUTION:
                trajectorys.append(f"--- 上一轮尝试（代码）---\n{record['context']}")
            else:  # self.RecordType.REFLECTION
                trajectorys.append(f"--- 评审员反馈 ---\n{record['content']}")
        return "\n\n".join(trajectorys)

    def clear(self):
        self.records.clear()


DEFAULT_REFLECTION_PROMPTS = {
    "initial": """
    请根据以下要求完成任务:
    
    任务: {task}
    
    请提供一个完整、准确的回答。
    """,
    "reflect": """
    请仔细审查一下回答，并找出可能的问题或修改空间。
    
    # 原始任务:
    {task}
    
    # 当前回答:
    {content}
    
    请分析这个回答的质量，指出不足之处，并提出具体的改进建议。
    如果回答已经很好，请回答"无需改进"。
    """,
    "refine": """
    请根据反馈意见改进你的回答:
    
    # 原始任务:
    {task}
    
    # 上一轮回答:
    {last_attempt}
    
    # 反馈意见:
    {feedback}
    
    请提供一个改进后的回答。
    """,
}


class ReflectionAgent(BaseAgent):
    def __init__(
        self,
        name: str,
        llm_client: AgentsLLM,
        system_prompt: str | None = None,
        config: Config | None = None,
        custom_prompts: str | None = None,
        max_steps: int = 3,
    ):
        super().__init__(
            name,
            llm_client,
            system_prompt,
            config,
            tool_registry=None,
            enable_tool_calling=False,
        )
        self.memory = Memory()
        self.max_steps = max_steps
        self.prompts = (
            custom_prompts if custom_prompts is not None else DEFAULT_REFLECTION_PROMPTS
        )

    def run(self, question: str):
        extra_body = {"thinking": {"type": "disabled"}}
        logger.warning("!!!为了加速，目前禁用了思考模式!")
        self.memory.clear()
        init_prompt = self.prompts["initial"].format(task=question)
        messages = [{"role": "user", "content": init_prompt}]
        print(f"initial step")
        init_code = self.llm.invoke(messages, extra_body=extra_body)
        print(f"--- initial output ---\n{init_code}\n")
        self.memory.add_record(Memory.RecordType.EXECUTION, init_code)
        for i in range(self.max_steps):
            print(f"--- step {i+1} ---")
            print("--- reflecting ---")
            last_code = self.memory.get_last_execution()
            reflection_prompt = self.prompts["reflect"].format(
                task=question, content=last_code
            )
            messages = [{"role": "user", "content": reflection_prompt}]
            feedback_parts: list[str] = []
            # using stream mode to avoid timeout
            for chunk in self.llm.stream_invoke(messages, extra_body=extra_body):
                print(chunk, end="", flush=True)
                feedback_parts.append(chunk)
            print()
            # feedback = self.llm.invoke(messages)
            feedback = "".join(feedback_parts)
            self.memory.add_record(Memory.RecordType.REFLECTION, feedback)

            if "无需改进" in feedback or "no need for improvement" in feedback.lower():
                print(
                    "\n✅ The reflection suggests the code needs no more changes; the task is done."
                )
                break

            refine_prompt = self.prompts["refine"].format(
                task=question, last_attempt=last_code, feedback=feedback
            )
            messages = [{"role": "user", "content": refine_prompt}]
            refine_code_parts: list[str] = []
            print(f"--- refine ---\n")
            for chunk in self.llm.stream_invoke(messages, extra_body=extra_body):
                print(chunk, end="", flush=True)
                refine_code_parts.append(chunk)
            print()
            # refine_code = self.llm.invoke(messages)
            refine_code = "".join(refine_code_parts)
            self.memory.add_record(Memory.RecordType.EXECUTION, refine_code)

        final_code = self.memory.get_last_execution()
        self._save_dialogue_to_history(question, final_code)
        # print(f"--- finish ---\n answer: ```python\n{final_code}\n```")
        return final_code
