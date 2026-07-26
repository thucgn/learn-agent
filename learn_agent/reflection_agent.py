from __future__ import annotations
from .agents_llm import AgentsLLM
from enum import Enum
from typing import Any
from .agent import Agent
from .config import Config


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


INITIAL_PROMPT_TEMPLATE = """
你是一位资深的Python程序员。请根据以下要求，编写一个Python函数。
你的代码必须包含完整的函数签名、文档字符串，并遵循PEP 8编码规范

要求: {question}

请直接输出代码，不要包含任何额外的解释。
"""

REFLECTION_PROMPT_TEMPLATE = """
你是一位极其严格的代码审查专家和资深算法工程师，对代码的性能有极致的要求。
你的任务是审查以下Python代码，并专注于其在<strong>算法效率</strong>上的主要瓶颈。

# 原始任务:
{question}

# 待审查的代码:
```python
{code}
```

请分析代码的时间复杂度，并思考是否存在一种<strong>算法上更优</strong>的解决方案来显著提升性能。如果存在，请清晰
地指出当前算法的不足，并给出具体的、可行的算法改进建议。如果代码在算法层面已经达到最优，则回答“无需改进”。

请直接输出你的反馈，不要包含任何额外的解释。
"""

REFINE_PROMPT_TEMPLATE = """
你是一位资深的Python程序员。你正在根据一位代码评审专家的反馈来优化你的代码。

# 原始任务
{question}

# 你上一轮尝试的代码：
{last_code}

# 评审员的反馈
{feedback}

请根据评审员的反馈，生成一个优化后的新版本代码。
你的代码必须包含完整的函数签名、文档字符串，并遵循PEP 8编码规范。
请直接输出优化后的代码，不要包含任何额外的解释。
"""


class ReflectionAgent(Agent):
    def __init__(
        self,
        name: str,
        llm_client: AgentsLLM,
        system_prompt: str | None = None,
        config: Config | None = None,
        max_steps: int = 3,
    ):
        self.llm_client = llm_client
        self.memory = Memory()
        self.max_steps = max_steps

    def run(self, question: str):
        init_prompt = INITIAL_PROMPT_TEMPLATE.format(question=question)
        messages = [{"role": "user", "content": init_prompt}]
        print(f"initial step")
        init_code = self.llm_client.think(messages)
        print(f"--- initial output ---\n{init_code}\n")
        self.memory.add_record(Memory.RecordType.EXECUTION, init_code)
        for i in range(self.max_steps):
            print(f"--- step {i+1} ---")
            print("--- reflecting ---")
            last_code = self.memory.get_last_execution()
            reflection_prompt = REFLECTION_PROMPT_TEMPLATE.format(
                question=question, code=last_code
            )
            messages = [{"role": "user", "content": reflection_prompt}]
            feedback = self.llm_client.think(messages)
            self.memory.add_record(Memory.RecordType.REFLECTION, feedback)

            if "无需改进" in feedback:
                print(
                    "\n✅ The reflection suggests the code needs no more changes; the task is done."
                )
                break

            print(f"--- feedback ---\n{feedback}")

            refine_prompt = REFINE_PROMPT_TEMPLATE.format(
                question=question, last_code=last_code, feedback=feedback
            )
            messages = [{"role": "user", "content": refine_prompt}]
            refine_code = self.llm_client.think(messages)
            self.memory.add_record(Memory.RecordType.EXECUTION, refine_code)

        final_code = self.memory.get_last_execution()
        # print(f"--- finish ---\n answer: ```python\n{final_code}\n```")
        return final_code
