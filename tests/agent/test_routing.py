def test_route_next_maps_assignee():
    from agent.supervisor.routing import route_next

    assert route_next({"next": "traffic_weather"}) == "traffic_weather"
    assert route_next({"next": "writer"}) == "writer"
    assert route_next({"next": "ask_user"}) == "ask_user"
    assert route_next({"next": "end"}) == "__end__"
