import logging
import os

from serpapi import SerpApiClient
from .tool_executor import add_builtin_tool

logger = logging.getLogger(__name__)


def search(query: str) -> str:
    logger.info(f"call [SerpApi] search: {query}")
    try:
        apiKey = os.getenv("SERPAPI_API_KEY")
        if not apiKey:
            logger.warning("SERPAPI_API_KEY is not setted in env!")
            return "ERROR: SERPAPI_API_KEY is not setted in env!"

        client = SerpApiClient(
            {
                "engine": "google",
                "q": query,
                "api_key": apiKey,
                "gl": "cn",
                "hl": "zh-cn",
            }
        )

        results = client.get_dict()

        if "answer_box_list" in results:
            return "\n".join(results["answer_box_list"])
        if "answer_box" in results and "answer" in results["answer_box"]:
            return results["answer_box"]["answer"]
        if "knowledge_graph" in results and "description" in results["knowledge_graph"]:
            return results["knowledge_graph"]["description"]
        if "organic_results" in results and results["organic_results"]:
            snippets = [
                f"{i + 1} {item.get('title', '')}\n{item.get('snippet', '')}"
                for i, item in enumerate(results["organic_results"][:3])
            ]
            return "\n\n".join(snippets)

        return f"sorry, no search results for {query}"

    except Exception as e:
        logger.error(f"serpapi error {e}")
        return f"ERROR: search error: {e}"


add_builtin_tool(
    name="Search",
    description=(
        "A web search engine. Use this tool when you need "
        "to answer questions about current events, facts, "
        "or information that is not available in your knowledge base."
    ),
    func=search,
)
