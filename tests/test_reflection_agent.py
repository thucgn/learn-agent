from learn_agent.agents_llm import AgentsLLM
from learn_agent.reflection_agent import ReflectionAgent


def test_reflection_agent():
    llm_client = AgentsLLM()
    agent = ReflectionAgent("反思助手", llm_client=llm_client)
    answer = agent.run("编写一个排序算法。")
    print(answer)
    assert answer is not None and len(answer) > 0
