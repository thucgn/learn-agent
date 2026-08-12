from learn_agent.plan_and_solve_agent import PlanAndSolveAgent
from learn_agent.agents_llm import AgentsLLM


def test_plan_and_solve_agent():
    question = (
        "一个水果店周一卖出了15个苹果。周二卖出的苹果数量是周一的两倍。"
        "周三卖出的数量比周二少了5个。请问这三天总共卖出了多少个苹果?"
    )
    llm_client = AgentsLLM()
    agent = PlanAndSolveAgent("planAndSolve", llm_client)
    answer = agent.run(question)
    print(answer)
    assert answer is not None
