import sys

from me_assistant.graph import run_agent


def main():
    query = " ".join(sys.argv[1:]).strip()

    if not query:
        raise ValueError(
            'Please provide a query, e.g. python scripts/run_agent.py "Compare ECU-850 and ECU-850b."'
        )

    result = run_agent(query)

    print("\n===== QUERY =====")
    print(result["query"])

    print("\n===== ROUTES =====")
    for route in result.get("routes", []):
        print(f"- {route}")

    print("\n===== ANSWER =====\n")
    print(result.get("answer", ""))

    print("\n===== SOURCES =====")
    for source in result.get("sources", []):
        print(f"- {source}")


if __name__ == "__main__":
    main()