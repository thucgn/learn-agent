from learn_agent.tool_executor import ToolExecutor
from learn_agent.tools import search
from dotenv import load_dotenv

load_dotenv()


def run_demo() -> int:
    te = ToolExecutor()
    description = (
        "A web search engine. Use this tool when you need "
        "to answer questions about current events, facts, "
        "or information that is not available in your knowledge base."
    )
    te.registerTool("Search", description, search)

    print("\n----- available tools -----")
    print(te.getAvailableTools())

    print("\n----- Action: Search['Nvidia 最新的GPU型号是什么'] -----")
    tool = te.getTool("Search")
    if tool:
        observation = tool("Nvidia 最新的GPU型号是什么")
        print("----- Observation -----")
        print(observation)
        return 0

    print("ERROR: no such tool: Search")
    return 1


def test_register_and_get_tool():
    executor = ToolExecutor()
    executor.registerTool("Search", "desc", search)

    assert executor.getTool("Search") is search


def test_demo_returns_success_without_api_key():
    assert run_demo() == 0
