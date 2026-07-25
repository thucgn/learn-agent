from __future__ import annotations

from .agent import Agent
from .config import Config
from .message import Message
from .agents_llm import AgentsLLM
from collections.abc import Iterator
import logging
import re

from hello_agents import ToolRegistry

logger = logging.getLogger(__name__)


class BaseAgent(Agent):
    def __init__(
        self,
        name: str,
        llm: AgentsLLM,
        system_prompt: str | None = None,
        config: Config | None = None,
        tool_registry: ToolRegistry | None = None,
        enable_tool_calling: bool = True,
    ):
        super().__init__(name, llm, system_prompt, config)
        self.tool_registry = tool_registry
        self.enable_tool_calling = enable_tool_calling
        logger.info(f"{name} initialized! enable tool calling: {enable_tool_calling}")

    def run(self, input_text: str, max_steps: int = 3, **kwargs) -> str:

        # build with system prompt, history, and tools
        messages = self._build_prompt(input_text)

        # simple run or run with tools
        if not self.enable_tool_calling:
            response = self.llm.invoke(messages=messages, **kwargs)
        else:
            response = self._run_with_tools(
                messages=messages, max_steps=max_steps, **kwargs
            )

        self._save_dialogue_to_history(input_text=input_text, response=response)
        return response

    def _run_with_tools(
        self, messages: list[dict[str, str]], max_steps: int, **kwargs
    ) -> str:

        final_response = None
        for step in range(max_steps):
            response = self.llm.invoke(messages, **kwargs)
            if self.enable_tool_calling:
                tool_calls = self._parse_tool_calls(response)
                if tool_calls:
                    logger.info(f"🔧 step {step}: total {len(tool_calls)} tool calls")
                    results: list[str] = []  # results of tool_calls
                    clean_response = response
                    #! execute tool_call one by one, may be parallel
                    for tcall in tool_calls:
                        result = self._execute_tool_call(
                            tcall["tool_name"], tcall["parameters"]
                        )
                        results.append(result)
                        # remove tool call of response
                        clean_response.replace(tcall["original"], "")

                    # add clean response and results of toolcalls to context
                    messages.append({"role": "assistant", "content": clean_response})
                    results_str = "\n\n".join(results)
                    messages.append(
                        {
                            "role": "user",
                            "content": f"工具执行结果:\n{results_str}\n\n请基于这些结果给出完整的回答。",
                        }
                    )
                    continue
            final_response = response
            break

        if not final_response:  # up to max_steps
            final_response = self.llm.invoke(messages, **kwargs)

        return final_response

    def stream_run(self, input_text: str, **kwargs) -> Iterator[str]:
        messages = self._build_prompt(input_text)
        response_part: list[str] = []
        response = self.llm.stream_invoke(messages=messages, **kwargs)
        for chunk in response:
            response_part.append(chunk)
            yield chunk

        self._save_dialogue_to_history(
            input_text=input_text, response="".join(response_part)
        )

    def _build_prompt(self, input_text: str) -> list[dict[str, str]]:

        # system prompt
        sys_prompt = self.system_prompt or "你是一个有用的AI助手"

        # tool prompt
        tools_decription = (
            self.tool_registry.get_tools_description() if self.tool_registry else None
        )
        tool_prompt = ""
        if (
            self.enable_tool_calling
            and tools_decription
            and tools_decription != "暂无可用工具"
        ):
            tool_prompt = f"""
            
            ## 可用工具
            你可以使用以下工具帮助回答问题:
            {tools_decription}
            
            ## 工具调用格式
            当需要使用工具时，请使用以下格式:
            `[TOOL_CALL:{{tool_name}}:{{parameters}}]`
            例如: `[TOOL_CALL:search:Python编程]` 或者 `[TOOL_CALL:memory:recall=用户信息]`
            
            工具调用结果会自动插入到对话中，然后你可以基于结果继续回答。
            """

        # construct context
        messages: list[dict[str, str]] = []
        messages.append({"role": "system", "content": sys_prompt + tool_prompt})

        # 2. history
        for msg in self._histroy:
            messages.append({"role": msg.role, "content": msg.content})

        # 3. user prompt
        messages.append({"role": "user", "content": input_text})
        return messages

    def _parse_tool_calls(self, text: str) -> list[dict[str, str]]:
        # extract tool calls in text to format: {"tool_name":..., "parameters":..., "original":...}
        pattern = r"\[TOOL_CALL:([^:]+):([^\]]+)\]"
        matches = re.findall(pattern, text)

        tool_calls: list[dict[str, str]] = []
        for name, params in matches:
            tool_calls.append(
                {
                    "tool_name": name.strip(),
                    "parameters": params.strip(),
                    "original": f"[TOOL_CALL]:{name}:{params}]",
                }
            )
        return tool_calls

    def _execute_tool_call(self, tool_name: str, parameters: str) -> str:
        logger.info(f"execute tool: {tool_name}, params: {parameters}")
        if not self.tool_registry:
            return f"错误: 没有配置工具注册表"
        if not self.enable_tool_calling:
            logger.error("call execute_tool_call, but enable_tool_calling is false")
            raise ValueError("没有启用tool call")

        try:
            if tool_name == "python_calculator":
                result = self.tool_registry.execute_tool(tool_name, parameters)
            else:
                params_dict = self._parse_tool_parameters(tool_name, parameters)
                tool = self.tool_registry.get_tool(tool_name)
                if not tool:
                    logger.error(f"no such tool: {tool_name}")
                    return f"错误: 未找到工具 {tool_name}"
                result = tool.run(params_dict)
            return f"工具 {tool_name} 执行结果: \n{result}"
        except Exception as e:
            logger.error(f"call tool {tool_name} failed, {e}")
            return f"工具调用失败:{e}"

    def _parse_tool_parameters(self, tool_name: str, parameters: str) -> dict[str, str]:
        params_dict: dict[str, str] = {}

        if "=" in parameters:  # key1=value1, key2=value2...
            pairs = parameters.split(",")
            for kv in pairs:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    params_dict[k.strip()] = v.strip()
        else:
            if tool_name == "memory":
                params_dict = {"action": "search", "query": parameters}
            else:
                params_dict = {"input": parameters}

        return params_dict

    def _save_dialogue_to_history(self, input_text: str, response: str):
        # save dialogue to history
        self.add_message(Message("user", input_text))
        self.add_message(Message("assistant", response))

    def add_tool(self, tool):
        if not self.tool_registry:
            self.tool_registry = ToolRegistry()
            self.enable_tool_calling = True

        self.tool_registry.register_tool(tool)
        logger.info(f"added tool {tool.name} ")

    def has_tools(self) -> bool:
        return self.enable_tool_calling and self.tool_registry is not None

    def remove_tool(self, tool_name: str) -> bool:
        if self.tool_registry:
            self.tool_registry.unregister(tool_name)
            return True
        return False

    def list_tools(self) -> list:
        if self.tool_registry:
            return self.tool_registry.list_tools()
        return []
