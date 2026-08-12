from ast import literal_eval

from .agents_llm import AgentsLLM
from .agent import Agent
from .config import Config
import logging

logger = logging.getLogger(__name__)

PLANNER_PROMPT_TEMPLATE = """
你是一个顶级的AI规划专家。你的任务是将用户提出的复杂问问题分解成一个由多个简单步骤组成的行动计划。
请确保计划中的每个步骤都是一个独立的、可执行的子任务，并且严格按照逻辑顺序排列。
你的输出必须是一个Python列表，其中每个元素都是一个描述子任务的字符串。

问题: {question}

请严格按照以下格式输出你的计划, ```python与```作为前后缀是必要的：
```python
["步骤1", "步骤2", "步骤3", ...]
```
"""


class Planner:
    def __init__(self, llm_client: AgentsLLM, prompt: str | None = None):
        self.llm_client = llm_client
        self._prompt = prompt or PLANNER_PROMPT_TEMPLATE

    def plan(self, question: str) -> list[str]:
        prompt = self._prompt.format(question=question)
        messages = [{"role": "user", "content": prompt}]

        print("--- planning ---")
        response = self.llm_client.think(messages=messages)

        try:
            plan_str = response.split("```python")[1].split("```")[0].strip()
            plan = literal_eval(plan_str)
            return plan if isinstance(plan, list) else []
        except (ValueError, SyntaxError, IndexError) as e:
            logger.error(f"parse plan failed: {e}, original response: {response}")
            return []
        except Exception as e:
            logger.error(f"parse plan failed: {e}")
            return []


EXECUTOR_PROMPT_TEMPLATE = """
你是一位顶级的AI执行专家。你的任务是严格按照给定的计划，一步步地解决问题。
你将收到原始问题、完整的计划、以及到目前为止已经完成的步骤和结果。
请你专注于解决“当前步骤”，并仅输出该步骤的最终答案，不要输出任何额外的解释或对话。

# 原始问题:
{question}

# 完整计划:
{plan}

# 历史步骤与结果
{history}

# 当前步骤
{current_step}

请仅输出针对“当前步骤”的回答:
"""


class Executor:
    def __init__(self, llm_client: AgentsLLM, prompt: str | None = None):
        self.llm_client = llm_client
        self._prompt = prompt or EXECUTOR_PROMPT_TEMPLATE

    def execute(self, question: str, plan: list[str]) -> str:
        history = ""
        for i, task in enumerate(plan):
            print(f"\n--- step {i+1} ---")
            prompt = self._prompt.format(
                question=question, plan=plan, history=history, current_step=task
            )
            messages = [{"role": "user", "content": prompt}]
            response = self.llm_client.think(messages)

            history += f"步骤{i+1}: {task} 结果: {response}\n\n"
            print(f"✅ 步骤 {i+1} 已经完成, 结果: {response}")

        answer = response
        return answer


class PlanAndSolveAgent(Agent):
    def __init__(
        self,
        name: str,
        llm: AgentsLLM,
        system_prompt: str | None = None,
        config: Config | None = None,
        custom_prompts: dict[str, str] | None = None,
    ):
        super().__init__(name, llm, system_prompt, config)
        planner_prompt = custom_prompts.get("planner") if custom_prompts else None
        executor_prompt = custom_prompts.get("executor") if custom_prompts else None
        self.planner = Planner(self.llm, planner_prompt)
        self.executor = Executor(self.llm, executor_prompt)

    def run(self, question: str) -> str:
        print(f"\n --- begin question: {question}")
        plan = self.planner.plan(question)
        if not plan:
            logger.error("plan failed, exit!")
            answer = "生成执行计划失败，任务终止！"
            self._save_dialogue_to_history(question, answer)
            return answer

        answer = self.executor.execute(question=question, plan=plan)
        self._save_dialogue_to_history(question, answer)
        return answer
