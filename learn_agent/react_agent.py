from .agents_llm import AgentsLLM
from hello_agents import ToolRegistry
from .config import Config
from .message import Message
from .base_agent import BaseAgent

# from .tool_executor import ToolExecutor
import logging
import re

logger = logging.getLogger(__name__)

REACT_PROMPT_TEMPLATE = """
你是一个具备推理和行动能力的AI助手。你可以通过思考分析问题，然后调用合适的工具来获取信息，最终给出准确的答案。

## 可用工具
{tools}

## 工作流程
请严格按照以下格式进行回应，每次只能执行一个步骤：

Thought: 分析当前问题，思考需要什么信息或采取什么行动。
Action: 选择一个行动，格式必须是以下之一:
- `[TOOL_CALL:{{tool_name}}:{{arguments}}]` - 调用指定工具
- `[FINISH:最终答案] - 当你有足够信息给出最终答案时

## 重要提醒
1. 每次回应必须包含Thought和Action两部分
2. 工具调用的格式必须严格遵循以上格式说明，例如: `[TOOL_CALL:search:Python编程]` 或者 `[TOOL_CALL:memory:recall=用户信息]`
3. 只有当你确信有足够信息回答问题时，才使用[FINISH:最终答案]
4. 如果工具返回的信息不够，继续使用其他工具或者相同工具的不同参数

## 当前任务
**Question** {question}

## 执行历史
{history}

现在开始你的推理和行动:
"""


class ReActAgent(BaseAgent):
    # def __init__(
    #     self, llm_client: AgentsLLM, tool_executor: ToolExecutor, max_steps: int = 5
    # ):
    #     self.llm_client = llm_client
    #     self.tool_executor = tool_executor
    #     self.max_steps = max_steps
    #     self.history = []

    def __init__(
        self,
        name: str,
        llm: AgentsLLM,
        system_prompt: str | None = None,
        config: Config | None = None,
        tool_registry: ToolRegistry | None = None,
        max_steps: int = 5,
        custom_prompt: str | None = None,
    ):
        super().__init__(
            name, llm, system_prompt, config, tool_registry, enable_tool_calling=True
        )
        self.max_steps = max_steps
        self.prompt_template = custom_prompt or REACT_PROMPT_TEMPLATE
        self.current_history: list[str] = []

    def _parse_output(self, text: str):
        thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", text, re.DOTALL)
        action_match = re.search(r"Action:\s*(.*?)$", text, re.DOTALL)
        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None
        return thought, action

    def _parse_action(self, action_text: str):
        match = re.match(r"(\w+)\[(.*)\]", action_text, re.DOTALL)
        if match:
            return match.group(1), match.group(2)
        return None, None

    def run(self, question: str, **kwargs) -> str:
        self.current_history = []
        for curr_step in range(self.max_steps):
            print(f"--- step: {curr_step+1} ---")

            tools_desc = self.tool_registry.get_tools_description()
            his_str = "\n".join(self.current_history)
            prompt = self.prompt_template.format(
                tools=tools_desc, question=question, history=his_str
            )

            messages = [{"role": "user", "content": prompt}]
            response = self.llm.invoke(messages, **kwargs)

            if not response:
                logger.error("no response of llm")
                break

            thought, action = self._parse_output(response)

            if not action:
                logger.error("no valid action, exit!")
                break

            if action.startswith("[FINISH:"):
                answer = re.match(r"\[FINISH:(.*)\]", action).group(1)  # type: ignore
                self.add_message(Message(role="user", content=question))
                self.add_message(Message(role="assistant", content=answer))
                print(f"🎉  Answer: {answer}")
                return answer

            # action
            tool_calls = self._parse_tool_calls(action)
            if not tool_calls:
                logger.warning("invalid action format")
                continue
            for tcall in tool_calls:
                tool_name = tcall["tool_name"]
                parameters = tcall["parameters"]
                print(f"🎬  Action: {tool_name}[{parameters}]")
                observation = self._execute_tool_call(tool_name, parameters)
                print(f"observation: {observation}")
                self.current_history.append(f"Action: {tool_name}")
                self.current_history.append(f"Observation: {observation}")

        logger.info(f"reach the max steps {self.max_steps} and stop!")
        answer = "抱歉，我无法再限定步数内完成这个任务。"
        self.add_message(Message(role="user", content=question))
        self.add_message(Message(role="assistant", content=answer))
        return answer
