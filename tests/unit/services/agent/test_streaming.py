from app.services.agent.streaming import extract_custom_event_text


def test_a_planner_direct_reply_is_text_for_the_caller():
    assert extract_custom_event_text(_custom("planner-direct-reply", "Hello!")) == "Hello!"


def test_an_explanation_of_plan_changes_is_text_for_the_caller():
    assert extract_custom_event_text(_custom("planner-plan-changes", "Added a step")) == "Added a step"


def test_a_planner_error_is_its_message():
    data = '<error>{"message": "The plan could not be created."}</error>'

    assert extract_custom_event_text(_custom("planner-error", data)) == "The plan could not be created."


def test_a_malformed_planner_error_is_ignored():
    assert extract_custom_event_text(_custom("planner-error", "<error>not json</error>")) is None


def test_events_that_only_drive_the_ui_have_no_text():
    for name in ("planner-plan-created", "subagent_call", "ui_tools", "notify_processing", "planner-message-start"):
        assert extract_custom_event_text(_custom(name, "<x/>")) is None, name


def test_an_empty_or_non_text_payload_has_no_text():
    assert extract_custom_event_text(_custom("planner-direct-reply", "")) is None
    assert extract_custom_event_text(_custom("planner-direct-reply", {"a": 1})) is None


def _custom(name: str, data) -> dict:
    return {"event": "on_custom_event", "name": name, "data": data}
