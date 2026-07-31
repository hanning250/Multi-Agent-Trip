"""Conditional routing helpers for the supervisor graph."""

from __future__ import annotations

from agent.supervisor.state import TripState

ROUTE_MAP: dict[str, str] = {
    "preference": "preference",
    "traffic_weather": "traffic_weather",
    "itinerary": "itinerary",
    "writer": "writer",
    "ask_user": "ask_user",
    "end": "__end__",
}


def route_next(state: TripState) -> str:
    """Map Header ``next`` assignee to a graph node name."""
    return ROUTE_MAP[state["next"]]
