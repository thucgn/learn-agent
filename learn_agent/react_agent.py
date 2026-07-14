from .agents_llm import AgentsLLM
from .tool_executor import ToolExecutor
import logging
import re

logger = logging.getLogger(__name__)

REACT_PROMPT_TEMPLATE = """
请注意，你是一个有能力调用外部工具的智能助手。

可用工具如下:
{tools}

请严格按照以下格式进行回应：

Thought: 你的思考过程，用于分析问题、拆解任务和规划下一步行动。
Action: 你决定采取的行动，必须是以下格式之一：
- '{{tool_name}}[{{tool_input}}]': 调用一个可用工具。
- 'Finish[最终答案]':当你认为已经获得最终答案时。
- 当你收集到足够的信息，可以回答用户的最终问题时，你必须在Action:字段后使用 Finish[最终答案] 来输出最终答案。

现在，请开始解决以下问题：
Question: {question}
History: {history}
"""


class ReActAgent:
    def __init__(
        self, llm_client: AgentsLLM, tool_executor: ToolExecutor, max_steps: int = 5
    ):
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        self.max_steps = max_steps
        self.history = []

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

    def run(self, question: str):
        self.history = []
        curr_step = 0
        while curr_step < self.max_steps:
            curr_step += 1
            print(f"--- step: {curr_step} ---")

            tools_desc = self.tool_executor.getAvailableTools()
            his_str = "\n".join(self.history)
            prompt = REACT_PROMPT_TEMPLATE.format(
                tools=tools_desc, question=question, history=his_str
            )

            messages = [{"role": "user", "content": prompt}]
            response = self.llm_client.think(messages)

            if not response:
                logger.error("no response of llm")
                break

            thought, action = self._parse_output(response)

            if thought:
                print(f"Thought: {thought}")

            if not action:
                logger.error("no valid action, exit!")
                break

            if action.startswith("Finish"):
                answer = re.match(r"Finish\[(.*)\]", action).group(1)  # type: ignore
                print(f"🎉  Answer: {answer}")
                return answer

            # action
            tool_name, tool_input = self._parse_action(action)
            if not tool_name or not tool_input:
                logger.warning("invalid action format")
                continue

            print(f"🎬  Action: {tool_name}[{tool_input}]")

            tool_func = self.tool_executor.getTool(tool_name)
            if not tool_func:
                observation = f"ERROR: no such tool '{tool_name}'"
            else:
                observation = tool_func(tool_input)

            print(f"👀 observation: {observation}")
            self.history.append(f"Action: {action}")
            self.history.append(f"Observation: {observation}")

        logger.info(f"reach the max steps {self.max_steps} and stop!")
        return None
