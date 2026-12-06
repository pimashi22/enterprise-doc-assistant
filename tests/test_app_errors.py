import httpx
import groq
import pytest

from provider_errors import invoke_with_provider_retry, provider_error_message


def make_status_error(error_type, status_code, message):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status_code, request=request)
    return error_type(message, response=response, body=None)


@pytest.mark.parametrize(
    ("error", "expected_message"),
    [
        (
            groq.APIConnectionError(
                request=httpx.Request("POST", "https://api.groq.com")
            ),
            "Could not connect to the AI provider.",
        ),
        (
            groq.APITimeoutError(
                request=httpx.Request("POST", "https://api.groq.com")
            ),
            "The AI provider took too long to respond.",
        ),
        (
            make_status_error(
                groq.AuthenticationError,
                401,
                "authentication failed",
            ),
            "The AI provider rejected the credentials.",
        ),
        (
            make_status_error(groq.APIStatusError, 503, "provider unavailable"),
            "HTTP 503",
        ),
        (RuntimeError("internal detail"), "An unexpected AI provider error"),
    ],
)
def test_provider_errors_are_converted_to_friendly_messages(
    error, expected_message
):
    message = provider_error_message(error)

    assert expected_message in message
    assert "internal detail" not in message


def test_rate_limit_message_includes_retry_hint():
    error = make_status_error(
        groq.RateLimitError,
        429,
        "Please try again in 2.5s",
    )

    message = provider_error_message(error)

    assert "rate limiting" in message
    assert "2.5s" in message


def test_transient_failures_retry_with_exponential_backoff_then_succeed():
    attempts = 0
    delays = []
    errors = []
    request = httpx.Request("POST", "https://api.groq.com")

    def invoke():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise groq.APIConnectionError(request=request)
        return "success"

    result = invoke_with_provider_retry(
        invoke,
        errors.append,
        sleeper=delays.append,
    )

    assert result == "success"
    assert attempts == 3
    assert delays == [1, 2]
    assert errors == []


def test_rate_limit_failure_is_retried():
    attempts = 0
    delays = []
    errors = []
    rate_limit = make_status_error(
        groq.RateLimitError,
        429,
        "Please try again in 1s",
    )

    def invoke():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise rate_limit
        return "success"

    result = invoke_with_provider_retry(
        invoke,
        errors.append,
        sleeper=delays.append,
    )

    assert result == "success"
    assert attempts == 2
    assert delays == [1]
    assert errors == []


def test_transient_failure_stops_after_maximum_attempts():
    attempts = 0
    delays = []
    errors = []
    request = httpx.Request("POST", "https://api.groq.com")

    def invoke():
        nonlocal attempts
        attempts += 1
        raise groq.APITimeoutError(request=request)

    result = invoke_with_provider_retry(
        invoke,
        errors.append,
        sleeper=delays.append,
    )

    assert result is None
    assert attempts == 3
    assert delays == [1, 2]
    assert len(errors) == 1
    assert "took too long" in errors[0]
