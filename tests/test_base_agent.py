from learn_agent.base_agent import BaseAgent
from learn_agent.agents_llm import AgentsLLM

from hello_agents import ToolRegistry
from hello_agents.tools import CalculatorTool


def test_base_agent_notool():
    llm = AgentsLLM(model="deepseek-v4-flash", provider="deepseek")
    agent = BaseAgent(
        name="base_agent",
        llm=llm,
        system_prompt="你是一个AI助手",
        enable_tool_calling=False,
    )

    print("--- invoke test ---")
    response = agent.run("介绍下你自己")

    assert response is not None

    print("--- history ---")
    history = agent.get_history()
    print(agent.get_history())
    assert len(history) == 2

    print("--- stream_invoke test ---")
    chunks = []
    for chunk in agent.stream_run("介绍一下CUDA"):
        print(chunk, end="", flush=True)
        chunks.append(chunk)
    print()
    assert len(chunks) > 0


def test_base_agent_with_tool():
    llm = AgentsLLM(model="deepseek-v4-flash", provider="deepseek")

    print("--- test with tool ---")
    tool_registry = ToolRegistry()
    calculator = CalculatorTool()
    tool_registry.register_tool(calculator)

    agent = BaseAgent(
        name="base_agent",
        llm=llm,
        system_prompt="你是一个AI助手，请用简洁明了的方式回答问题",
        tool_registry=tool_registry,
    )

    response = agent.run("请帮我计算15*8+32，如果有工具，优先使用工具")
    print(f"计算结果 {response}")

    print("--- tool management ---")
    agent2 = BaseAgent(
        name="base_agent2",
        llm=llm,
        system_prompt="你是一个AI助手，请用简洁明了的方式回答问题",
    )
    print(f"before add tool: {agent2.has_tools()}")
    agent2.add_tool(calculator)
    print(f"after add tool: {agent2.has_tools()}")
    print(f"available tools: {agent2.list_tools()}")

    assert response is not None
    assert len(agent2.list_tools()) > 0
