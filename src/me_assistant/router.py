from __future__ import annotations

import re


ROUTE_PATTERNS = {
    "ECU_700": re.compile(r"(?<![\w-])(?:ecu[-\s]?)?(?:700|750)(?!\w)", re.IGNORECASE),
    "ECU_800_BASE": re.compile(r"(?<![\w-])(?:ecu[-\s]?)?(?:800|850)(?!\w)", re.IGNORECASE),
    "ECU_800_PLUS": re.compile(r"(?<![\w-])(?:ecu[-\s]?)?850b(?!\w)", re.IGNORECASE),
}

PLUS_PATTERN = re.compile(
    r"\b(?:plus|addendum|enhanced|ai accelerator|npu)\b",
    re.IGNORECASE,
)

SOURCE_MAPPING = {
    "ECU_700": ["ECU-700_Series_Manual.md"],
    "ECU_800_BASE": ["ECU-800_Series_Base.md"],
    "ECU_800_PLUS": ["ECU-800_Series_Plus.md"],
}


def route_query(query: str) -> list[str]:
    """
    Route the user query to relevant ECU documentation groups.

    Available routes:
    - ECU_700: ECU-700 series documentation
    - ECU_800_BASE: ECU-800 base documentation, including ECU-850
    - ECU_800_PLUS: ECU-800 plus/addendum documentation, including ECU-850b
    """

    routes = [route for route, pattern in ROUTE_PATTERNS.items() if pattern.search(query)]

    if PLUS_PATTERN.search(query):
        routes.append("ECU_800_PLUS")

    routes = list(dict.fromkeys(routes))

    if not routes:
        routes = ["ECU_700", "ECU_800_BASE", "ECU_800_PLUS"]

    return routes


def route_to_sources(routes: list[str]) -> list[str]:
    """
    Map logical routes to source file names.
    Adjust these file names if your local data files use different names.
    """

    sources: list[str] = []
    for route in routes:
        sources.extend(SOURCE_MAPPING.get(route, []))

    return sources
