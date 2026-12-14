from src.agents.multimodal_qa import build_openai_payload


def test_build_openai_payload():
    base64_uri = "data:audio/wav;base64,dummy=="
    system_prompt = "You are a test AI."
    user_prompt = "Test user prompt."

    payload = build_openai_payload(base64_uri, system_prompt, user_prompt)

    assert len(payload) == 2
    assert payload[0] == {"role": "system", "content": system_prompt}

    assert payload[1]["role"] == "user"
    assert len(payload[1]["content"]) == 2

    assert payload[1]["content"][0]["type"] == "input_audio"
    assert payload[1]["content"][0]["input_audio"]["data"] == "dummy=="
    assert payload[1]["content"][0]["input_audio"]["format"] == "wav"

    assert payload[1]["content"][1]["type"] == "text"
    assert payload[1]["content"][1]["text"] == user_prompt
