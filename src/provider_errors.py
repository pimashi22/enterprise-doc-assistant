"""Provider error messages and retry behavior for the Streamlit app."""

import re
import time

import groq

from config import MAX_PROVIDER_ATTEMPTS, RETRY_BACKOFF_BASE_SECONDS


def provider_error_message(error):
    if isinstance(error, groq.RateLimitError):
        match = re.search(
            r"try again in\s+((?:\d+m\s*)?\d+(?:\.\d+)?s)",
            str(error),
            re.IGNORECASE,
        )
        if match:
            wait_time = match.group(1).replace(" ", "")
            return (
                "The AI provider is rate limiting requests. "
                f"Please try again in approximately {wait_time}."
            )
        return "The AI provider is rate limiting requests. Please wait and try again."
    if isinstance(error, groq.APITimeoutError):
        return "The AI provider took too long to respond. Please try again."
    if isinstance(error, groq.APIConnectionError):
        return (
            "Could not connect to the AI provider. Check your connection "
            "and try again."
        )
    if isinstance(error, groq.AuthenticationError):
        return (
            "The AI provider rejected the credentials. Check that GROQ_API_KEY "
            "is valid."
        )
    if isinstance(error, groq.APIStatusError):
        return (
            "The AI provider returned an error "
            f"(HTTP {error.status_code}). Please try again later."
        )
    return "An unexpected AI provider error occurred. Please try again."


def invoke_with_provider_retry(invoke, show_error, sleeper=time.sleep):
    """Invoke once, retry transient provider failures, and report friendly errors."""
    retryable_errors = (
        groq.RateLimitError,
        groq.APIConnectionError,
        groq.APITimeoutError,
    )
    for attempt in range(MAX_PROVIDER_ATTEMPTS):
        try:
            return invoke()
        except Exception as error:
            if (
                isinstance(error, retryable_errors)
                and attempt + 1 < MAX_PROVIDER_ATTEMPTS
            ):
                sleeper(RETRY_BACKOFF_BASE_SECONDS * (2**attempt))
                continue
            show_error(provider_error_message(error))
            return None
    return None
