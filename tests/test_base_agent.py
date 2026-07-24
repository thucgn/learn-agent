from learn_agent.base_agent import BaseAgent
from learn_agent.agents_llm import AgentsLLM


def test_base_agent():
    llm = AgentsLLM(model="deepseek-v4-flash", provider="deepseek")
    agent = BaseAgent(name="base_agent", llm=llm, system_prompt="你是一个AI助手")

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
