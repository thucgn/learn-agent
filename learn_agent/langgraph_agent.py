from typing import TypedDict, Annotated, Dict, List
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from tavily import TavilyClient
import os
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, AIMessage, AnyMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

from learn_agent.agents_llm import (
    LLM_API_KEY_ENV,
    LLM_BASE_URL_ENV,
    LLM_MODEL_ID_ENV,
    LLM_TIMEOUT_ENV,
)


class SearchState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    user_query: str  # user_query = llm.understand(original query)
    search_query: str  # for tavily api
    search_results: str  # result of tavily api
    final_answer: str
    step: str  # current step


llm_client = init_chat_model(
    model=f"deepseek:{os.getenv(LLM_MODEL_ID_ENV)}",
    temperature=0.5,
    max_tokens=None,
    timeout=os.getenv(LLM_TIMEOUT_ENV) or 30,
)

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


def understand_query_node(state: SearchState) -> Dict:
    user_message = state["messages"][-1].content
    understand_prompt = f""" 分析用户的查询: '{user_message}'
    请完成两个任务:
    1. 简要总结用户想要了解什么
    2. 生成最适合搜索引擎的搜索内容（中英文均可，要精准）
    
    严格按照下面格式输出:
    理解: [用户需求总结]
    搜索内容: [用户搜索关键词]
    """
    response = llm_client.invoke([SystemMessage(content=understand_prompt)])
    print(f"--- understand response --- \n {response}")
    response_text = response.content

    search_query = (
        response_text.split("搜索内容:")[1].strip()
        if "搜索内容:" in response_text
        else user_message
    )

    return {
        "user_query": response_text,
        "search_query": search_query,
        "step": "understood",
        "messages": [AIMessage(content=f"我将为您搜索: {search_query}")],
    }


def tavily_search_node(state: SearchState) -> Dict:
    search_query = state["search_query"]
    try:
        print(f"🔍 searching: {search_query}")
        response = tavily_client.search(
            query=search_query, search_depth="basic", max_results=5, include_answer=True
        )
        formatted_results: List[str] = []
        for result in response.get("results", []):
            formatted_results.append(f"- {result['title']}: {result['content']}")

        if not formatted_results:
            raise Exception("no search results")

        search_results = "\n\n".join(formatted_results)
        # print(f"search_results: {search_results}")

        return {
            "search_results": search_results,
            "step": "searched",
            "messages": [AIMessage(content="✅ 搜索完成!正在整理答案...")],
        }
    except Exception as e:
        return {
            "search_results": f"搜索失败: {e}",
            "step": "search_failed",
            "messages": [AIMessage(content="❌ 搜索遇到问题失败...")],
        }


def generate_answer_node(state: SearchState) -> Dict:
    if state["step"] == "search_failed":
        fallback_prompt = f"搜索API暂时不可用，请基于您的知识回答用户的问题: \n用户问题: {state['user_query']}"
        response = llm_client.invoke([SystemMessage(content=fallback_prompt)])
    else:
        answer_prompt = f"""基于以下搜索结果为用户提供完整、准确的答案:
        用户问题: {state['user_query']}
        搜索结果: {state['search_results']}
        请综合搜索结果，提供准确、有用的回答..."""
        response = llm_client.invoke([SystemMessage(content=answer_prompt)])

    return {
        "final_answer": response.content,
        "step": "completed",
        "messages": [AIMessage(content=response.content)],
    }


def create_search_assistant():
    workflow = StateGraph(SearchState)

    workflow.add_node("understand", understand_query_node)
    workflow.add_node("search", tavily_search_node)
    workflow.add_node("answer", generate_answer_node)

    workflow.add_edge(START, "understand")
    workflow.add_edge("understand", "search")
    workflow.add_edge("search", "answer")
    workflow.add_edge("answer", END)

    memory = InMemorySaver()
    app = workflow.compile(checkpointer=memory)
    return app
