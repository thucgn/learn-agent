from learn_agent.react_agent import ReActAgent
from learn_agent.agents_llm import AgentsLLM
from learn_agent.tools import search
from learn_agent.tool_executor import ToolExecutor


def test_reactagent():
    tool_executor = ToolExecutor()
    tool_executor.registerBuiltinTools()

    react_agent = ReActAgent(AgentsLLM(), tool_executor)
    react_agent.run("Nvidia 最新的GPU型号是什么")

    assert 1
