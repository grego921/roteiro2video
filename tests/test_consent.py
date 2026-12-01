import pytest

from roteiro2video.config import ConfigError


def test_chatterbox_backend_refuses_without_consent():
    from roteiro2video.tts.chatterbox_backend import ChatterboxBackend

    with pytest.raises(ConfigError):
        ChatterboxBackend(language_id="pt", audio_prompt_path="ref.wav", consent_confirmed=False)
