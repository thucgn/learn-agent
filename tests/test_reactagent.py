from learn_agent.react_agent import ReActAgent
from learn_agent.agents_llm import AgentsLLM

# from learn_agent.tools import search
# from learn_agent.tool_executor import ToolExecutor
from hello_agents import ToolRegistry
from hello_agents.tools import SearchTool


def test_reactagent():
    tool_registry = ToolRegistry()
    tool_registry.register_tool(SearchTool())
    react_agent = ReActAgent("reactagent", AgentsLLM(), tool_registry=tool_registry)
    response = react_agent.run("Nvidia 最新的GPU型号是什么")

    assert True
