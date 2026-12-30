"""No external provider requests; simulate Groq's structured generation errors."""

from unittest.mock import Mock

import httpx
import pytest
from groq import BadRequestError

from src.config import invoke_structured
from src.schemas import Draft


@pytest.mark.parametrize("code", ["json_validate_failed", "invalid_request_error"])
def test_only_json_generation_failure_uses_schema_fallback(code):
    response = httpx.Response(400, request=httpx.Request("POST", "https://example.org"))
    failure = BadRequestError("invalid", response=response, body={"error": {"code": code}})
    model = Mock(model_name="openai/gpt-oss-20b")
    model.with_structured_output.return_value.invoke.side_effect = [failure, Draft(claims=[])]
    if code == "json_validate_failed":
        assert invoke_structured(model, Draft, []).claims == []
        assert model.with_structured_output.call_count == 2
        model.with_structured_output.assert_called_with(Draft)
    else:
        with pytest.raises(BadRequestError):
            invoke_structured(model, Draft, [])
        assert model.with_structured_output.call_count == 1
