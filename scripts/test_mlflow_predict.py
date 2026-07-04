import argparse

import mlflow
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_uri", help="MLflow model URI, for example runs:/<run-id>/model")
    args = parser.parse_args()

    print(f"Loading model from: {args.model_uri}")
    model = mlflow.pyfunc.load_model(args.model_uri)

    input_df = pd.DataFrame(
        {
            "query": [
                "Compare ECU-850 and ECU-850b.",
                "What is the CAN bus speed of ECU-750?",
            ]
        }
    )

    result = model.predict(input_df)

    print("\n===== MLflow Predict Result =====")
    print(result)


if __name__ == "__main__":
    main()
