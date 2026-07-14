from learn_agent.tool_executor import ToolExecutor
from learn_agent.tools import search
from dotenv import load_dotenv

load_dotenv()


def test_tool_search():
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
        assert 1
    else:
        print("ERROR: no such tool: Search")
        assert 0
