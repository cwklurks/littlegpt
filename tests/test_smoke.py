import os
import pytest
from lib.model import DEFAULT_BASE_MODEL, generate, load_base_model


@pytest.mark.skipif(
    os.environ.get("LITTLEGPT_MODEL_ID") is None,
    reason="Skip smoke test unless LITTLEGPT_MODEL_ID is set to available weights",
)
def test_generate_smoke():
    tokenizer, model = load_base_model(DEFAULT_BASE_MODEL)
    output = generate(model, tokenizer, "Test:", max_new_tokens=8, temperature=0.0, top_p=1.0)
    assert isinstance(output, str)
    assert output.strip() != ""
