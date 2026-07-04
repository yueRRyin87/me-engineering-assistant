from __future__ import annotations

from pathlib import Path

import pandas as pd
import mlflow.pyfunc


class MEEngineeringAssistantModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        model_config = context.model_config or {}
        artifact_path = context.artifacts.get("chroma_db")

        from me_assistant import config, graph, retriever

        if artifact_path:
            config.CHROMA_DIR = Path(artifact_path)

        config.CHROMA_COLLECTION = model_config.get(
            "chroma_collection",
            config.CHROMA_COLLECTION,
        )
        config.EMBEDDING_MODEL = model_config.get("embedding_model", config.EMBEDDING_MODEL)
        config.OLLAMA_MODEL = model_config.get("ollama_model", config.OLLAMA_MODEL)
        retriever.get_vectorstore.cache_clear()
        graph.get_llm.cache_clear()

    def predict(self, context, model_input):
        if isinstance(model_input, pd.DataFrame):
            if "query" not in model_input.columns:
                raise ValueError("model_input DataFrame must contain a 'query' column.")
            queries = model_input["query"].tolist()
        elif isinstance(model_input, dict):
            if "query" not in model_input:
                raise ValueError("model_input dict must contain a 'query' field.")
            queries = model_input["query"]
        else:
            raise ValueError("model_input must be a pandas DataFrame or dict with a 'query' field.")

        if isinstance(queries, str):
            queries = [queries]
        elif not isinstance(queries, (list, tuple)):
            raise ValueError("'query' must be a string or a list of strings.")

        if not queries or any(not isinstance(query, str) or not query.strip() for query in queries):
            raise ValueError("Every query must be a non-empty string.")

        from me_assistant.graph import run_agent

        results = []

        for query in queries:
            result = run_agent(query)
            results.append(
                {
                    "query": result.get("query"),
                    "routes": result.get("routes", []),
                    "answer": result.get("answer", ""),
                    "sources": result.get("sources", []),
                }
            )

        return pd.DataFrame(results)
