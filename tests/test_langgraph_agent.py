from learn_agent.langgraph_agent import create_search_assistant
from langchain.messages import HumanMessage


def test_langgraph_agent():
    app = create_search_assistant()
    messages = [HumanMessage(content="明天我要去北京，天气怎么样？有合适的景点吗？")]
    config = {"configurable": {"thread_id": "alice"}}
    messages = app.invoke(input={"messages": messages}, config=config)
    for m in messages["messages"]:
        m.pretty_print()

    assert 1
