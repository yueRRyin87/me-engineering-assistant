from me_assistant.router import route_query, route_to_sources


def test_route_ecu_750_to_ecu_700():
    routes = route_query("What is the CAN bus speed of ECU-750?")
    assert "ECU_700" in routes
    assert "ECU_800_BASE" not in routes
    assert "ECU_800_PLUS" not in routes


def test_route_ecu_850_to_ecu_800_base():
    routes = route_query("What is the processor of ECU-850?")
    assert "ECU_800_BASE" in routes


def test_route_ecu_850b_to_plus_and_base_for_comparison():
    routes = route_query("Compare ECU-850 and ECU-850b.")
    assert "ECU_800_PLUS" in routes
    assert "ECU_800_BASE" in routes


def test_route_ecu_850b_only_to_plus():
    assert route_query("What is the processor of ECU-850b?") == ["ECU_800_PLUS"]


def test_route_model_without_separator():
    assert route_query("Compare ECU850 with ECU850b.") == ["ECU_800_BASE", "ECU_800_PLUS"]


def test_do_not_match_model_number_inside_another_number():
    routes = route_query("The batch contains 1850 units.")
    assert routes == ["ECU_700", "ECU_800_BASE", "ECU_800_PLUS"]


def test_route_unknown_query_to_all_sources():
    routes = route_query("What are the supported deployment options?")
    assert "ECU_700" in routes
    assert "ECU_800_BASE" in routes
    assert "ECU_800_PLUS" in routes


def test_route_to_sources():
    sources = route_to_sources(["ECU_800_BASE", "ECU_800_PLUS"])
    assert "ECU-800_Series_Base.md" in sources
    assert "ECU-800_Series_Plus.md" in sources
