from types import SimpleNamespace
from unittest.mock import Mock, patch

from me_assistant.graph import run_agent


@patch("me_assistant.graph.get_llm")
@patch("me_assistant.graph.retrieve_documents")
def test_run_agent_compare_ecu_850_and_850b(mock_retrieve, mock_get_llm):
    mock_retrieve.return_value = [
        SimpleNamespace(
            page_content="ECU-850 has 2 GB RAM.",
            metadata={"source": "ECU-800_Series_Base.md"},
        ),
        SimpleNamespace(
            page_content="ECU-850b has 4 GB RAM.",
            metadata={"source": "ECU-800_Series_Plus.md"},
        ),
    ]

    llm = Mock()
    llm.invoke.return_value.content = "ECU-850 has 2 GB RAM; ECU-850b has 4 GB RAM."
    mock_get_llm.return_value = llm

    result = run_agent("Compare ECU-850 and ECU-850b.")

    assert result["query"] == "Compare ECU-850 and ECU-850b."
    assert result["routes"] == ["ECU_800_BASE", "ECU_800_PLUS"]
    assert result["answer"] == "ECU-850 has 2 GB RAM; ECU-850b has 4 GB RAM."
    assert result["sources"] == [
        "ECU-800_Series_Base.md",
        "ECU-800_Series_Plus.md",
    ]

    mock_retrieve.assert_called_once_with(
        query="Compare ECU-850 and ECU-850b.",
        routes=["ECU_800_BASE", "ECU_800_PLUS"],
        k_per_source=8,
    )
    llm.invoke.assert_called_once()


@patch("me_assistant.graph.get_llm")
@patch("me_assistant.graph.retrieve_documents")
def test_run_agent_returns_fallback_when_no_documents(mock_retrieve, mock_get_llm):
    mock_retrieve.return_value = []

    result = run_agent("What is the CAN bus speed of ECU-750?")

    assert result["routes"] == ["ECU_700"]
    assert result["sources"] == []
    assert result["answer"] == "Not enough information in ECU documents."
    mock_get_llm.assert_not_called()
