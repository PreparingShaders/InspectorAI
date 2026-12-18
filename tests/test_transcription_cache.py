from transcription import TranscriptionResult
import transcription_cache


def test_transcription_cache_persists_and_respects_ttl():
    result = TranscriptionResult(
        original="hello", translation="привет", language="en", model="gemini",
    )
    transcription_cache.save_cached_transcription("file-1", result)
    loaded = transcription_cache.get_cached_transcription("file-1")
    assert loaded == result
    assert transcription_cache.get_cached_transcription("file-1", ttl_seconds=-1) is None
    assert transcription_cache.get_cached_transcription("file-1") is None


def test_transcription_cache_ignores_empty_results():
    transcription_cache.save_cached_transcription("file-2", TranscriptionResult(original=""))
    assert transcription_cache.get_cached_transcription("file-2") is None
