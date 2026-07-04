import mlflow
import pandas as pd
from mlflow.models import infer_signature

from me_assistant.config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    EMBEDDING_MODEL,
    OLLAMA_MODEL,
    PROJECT_ROOT,
)
from me_assistant.mlflow_model import MEEngineeringAssistantModel


def main():
    if not CHROMA_DIR.is_dir():
        raise FileNotFoundError(
            f"Chroma database not found at {CHROMA_DIR}. Run scripts/ingest.py first."
        )

    mlflow.set_experiment("me-engineering-assistant")

    input_example = pd.DataFrame(
        {
            "query": [
                "Compare ECU-850 and ECU-850b."
            ]
        }
    )
    output_example = pd.DataFrame(
        {
            "query": ["Compare ECU-850 and ECU-850b."],
            "routes": [["ECU_800_BASE", "ECU_800_PLUS"]],
            "answer": ["Example agent response."],
            "sources": [["ECU-800_Series_Base.md", "ECU-800_Series_Plus.md"]],
        }
    )
    signature = infer_signature(input_example, output_example)

    with mlflow.start_run() as run:
        model_info = mlflow.pyfunc.log_model(
            name="model",
            python_model=MEEngineeringAssistantModel(),
            artifacts={"chroma_db": str(CHROMA_DIR)},
            code_paths=[str(PROJECT_ROOT / "src" / "me_assistant")],
            input_example=input_example,
            signature=signature,
            model_config={
                "chroma_collection": CHROMA_COLLECTION,
                "embedding_model": EMBEDDING_MODEL,
                "ollama_model": OLLAMA_MODEL,
            },
            pip_requirements=[
                "mlflow",
                "pandas",
                "langgraph",
                "langchain-ollama",
                "langchain-huggingface",
                "langchain-chroma",
                "sentence-transformers",
                "chromadb",
                "python-dotenv",
            ],
        )

        print("MLflow model logged successfully.")
        print(f"Run ID: {run.info.run_id}")
        print(f"Model URI: {model_info.model_uri}")


if __name__ == "__main__":
    main()
