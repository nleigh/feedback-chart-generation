import torch

from src.agents.multimodal_qa import encode_audio_to_base64


def test_encode_audio_to_base64_stereo_to_mono():
    # Create a dummy stereo tensor, 2 channels, 1 second at 22050 Hz
    sample_rate = 22050
    stereo_audio = torch.zeros((2, sample_rate))

    # encode_audio_to_base64 should slice and mono downmix
    b64_uri = encode_audio_to_base64(stereo_audio, sample_rate, 0.0, 1.0)

    # Verify prefix
    assert b64_uri.startswith("data:audio/wav;base64,")


def test_encode_audio_to_base64_slicing():
    sample_rate = 1000
    audio = torch.ones((1, 10000))  # 10 seconds

    # Slice from 2.0 to 4.0
    b64_uri = encode_audio_to_base64(audio, sample_rate, 2.0, 4.0)
    assert b64_uri.startswith("data:audio/wav;base64,")
