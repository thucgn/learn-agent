import logging
from typing import Any, Callable, Dict, Optional

_BUILTIN_TOOLS = []


def add_builtin_tool(name: str, description: str, func: Callable):
    _BUILTIN_TOOLS.append({"name": name, "description": description, "func": func})


logger = logging.getLogger(__name__)


class ToolExecutor:
    def __init__(self) -> None:
        self.all_tools: Dict[str, Dict[str, Any]] = {}

    def registerTool(self, name: str, description: str, func: Callable):
        if name in self.all_tools:
            logger.warning(f"tool {name} already exists and will be overwritten!")
        self.all_tools[name] = {"description": description, "func": func}
        logger.info(f"tool {name} has been registered.")

    def registerBuiltinTools(self):
        for tool in _BUILTIN_TOOLS:
            self.registerTool(tool["name"], tool["description"], tool["func"])

    def getTool(self, name: str) -> Optional[Callable]:
        return self.all_tools.get(name, {}).get("func")

    def getAvailableTools(self) -> str:
        return "\n".join(
            [
                f"- {name}: {info['description']}"
                for name, info in self.all_tools.items()
            ]
        )
