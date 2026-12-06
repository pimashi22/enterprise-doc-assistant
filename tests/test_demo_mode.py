import pytest

from config import (
    DEMO_MAX_QUESTIONS,
    demo_question_limit_reached,
    parse_demo_mode,
)


@pytest.mark.parametrize("value", ["true", "TRUE", "1", "yes", "YeS", " yes "])
def test_demo_mode_accepts_enabled_values(value):
    assert parse_demo_mode(value) is True


@pytest.mark.parametrize(
    "value",
    [None, "", "false", "0", "no", "on", " trueish "],
)
def test_demo_mode_defaults_to_disabled_for_other_values(value):
    assert parse_demo_mode(value) is False


def test_demo_question_limit_is_fifteen_and_blocks_only_after_limit():
    assert DEMO_MAX_QUESTIONS == 15
    assert demo_question_limit_reached(14) is False
    assert demo_question_limit_reached(15) is True
