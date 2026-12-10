import capabilities


def versioned(monkeypatch, value):
    monkeypatch.setattr(capabilities, "distribution_version", lambda name: value)


def test_version_at_least_accepts_releases_and_development_builds(monkeypatch):
    versioned(monkeypatch, "5.27.0")
    assert capabilities.version_at_least("transformers", (5, 27))
    versioned(monkeypatch, "5.28.0.dev0")
    assert capabilities.version_at_least("transformers", (5, 23))
    versioned(monkeypatch, "5.5.4")
    assert not capabilities.version_at_least("transformers", (5, 23))
    versioned(monkeypatch, None)
    assert not capabilities.version_at_least("transformers", (5, 27))


def test_model_capabilities_follow_transformers_version(monkeypatch):
    versioned(monkeypatch, "5.27.0")
    assert capabilities.has_cohere_asr_v2()
    assert capabilities.has_nemotron3_diarization()
    versioned(monkeypatch, "5.22.0")
    assert not capabilities.has_cohere_asr_v2()
    assert not capabilities.has_nemotron3_diarization()
    versioned(monkeypatch, "5.23.0")
    assert not capabilities.has_cohere_asr_v2()
    assert capabilities.has_nemotron3_diarization()


def test_cohere2_also_needs_torchaudio(monkeypatch):
    monkeypatch.setattr(capabilities, "has_cohere_asr_v2", lambda: True)
    monkeypatch.setattr(capabilities, "has_torchaudio", lambda: True)
    assert capabilities.can_run_cohere2()
    monkeypatch.setattr(capabilities, "has_torchaudio", lambda: False)
    assert not capabilities.can_run_cohere2()
