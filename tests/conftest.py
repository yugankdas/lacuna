import pytest

from agent_harness.invention.groq_retry import reset_provider_rate_limit_state


@pytest.fixture(autouse=True)
def reset_groq_rate_limit_state():
    reset_provider_rate_limit_state()
    yield
    reset_provider_rate_limit_state()
