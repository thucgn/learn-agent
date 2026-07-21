import logging
from collections.abc import Callable
from typing import Any

_BUILTIN_TOOLS = []


def add_builtin_tool(name: str, description: str, func: Callable):
    _BUILTIN_TOOLS.append({"name": name, "description": description, "func": func})


logger = logging.getLogger(__name__)


class ToolExecutor:
    def __init__(self) -> None:
        self.all_tools: dict[str, dict[str, Any]] = {}

    def registerTool(self, name: str, description: str, func: Callable):
        if name in self.all_tools:
            logger.warning(f"tool {name} already exists and will be overwritten!")
        self.all_tools[name] = {"description": description, "func": func}
        logger.info(f"tool {name} has been registered.")

    def registerBuiltinTools(self):
        for tool in _BUILTIN_TOOLS:
            self.registerTool(tool["name"], tool["description"], tool["func"])

    def getTool(self, name: str) -> Callable | None:
        return self.all_tools.get(name, {}).get("func")

    def getAvailableTools(self) -> str:
        return "\n".join(
            [
                f"- {name}: {info['description']}"
                for name, info in self.all_tools.items()
            ]
        )
