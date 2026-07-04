from __future__ import annotations

from functools import lru_cache
from typing import TypedDict

from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama

from me_assistant import config
from me_assistant.router import route_query
from me_assistant.retriever import retrieve_documents


class AgentState(TypedDict, total=False):
    query: str
    routes: list[str]
    context: str
    sources: list[str]
    answer: str


@lru_cache(maxsize=1)
def get_llm() -> ChatOllama:
    return ChatOllama(
        model=config.OLLAMA_MODEL,
        temperature=0,
    )


def route_node(state: AgentState) -> AgentState:
    query = state["query"]
    routes = route_query(query)

    return {"routes": routes}


def retrieve_node(state: AgentState) -> AgentState:
    query = state["query"]
    routes = state["routes"]

    docs = retrieve_documents(query=query, routes=routes, k_per_source=8)

    context_parts: list[str] = []
    sources: set[str] = set()

    for doc in docs:
        context_parts.append(doc.page_content)
        source = doc.metadata.get("source")
        if source:
            sources.add(source)

    return {
        "context": "\n\n".join(context_parts),
        "sources": sorted(sources),
    }


def generate_node(state: AgentState) -> AgentState:
    query = state["query"]
    context = state.get("context", "")
    sources = state.get("sources", [])
    routes = state.get("routes", [])

    if not context.strip():
        return {
            "answer": "Not enough information in ECU documents.",
        }

    prompt = f"""
You are an ECU engineering assistant.

STRICT RULES:
- Use ONLY the provided ECU documentation context.
- Do NOT infer, assume, or guess missing specifications.
- If a value is not explicitly stated in the context, write "Not specified in the provided documentation."
- Do not use phrases like "likely", "probably", "typically", or "may".
- When comparing products, only compare fields that are explicitly available in the context.
- Always include source document names.

Routed documentation groups:
{routes}

Available source documents:
{sources}

Context:
{context}

User question:
{query}

Please provide:
1. A direct answer.
2. A concise comparison table if the question asks for comparison.
3. Source document names.
"""

    answer = get_llm().invoke(prompt).content

    return {"answer": answer}


@lru_cache(maxsize=1)
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("route", route_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)

    graph.set_entry_point("route")
    graph.add_edge("route", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


def run_agent(query: str) -> AgentState:
    app = build_graph()
    return app.invoke({"query": query})
