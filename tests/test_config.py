from switchboard.config import Settings


def test_default_settings_and_cost_estimation() -> None:
    settings = Settings()
    assert settings.provider_mode == "replay"
    assert settings.cache_threshold == 0.90
    assert settings.route_threshold == 0.50

    slm_cost = settings.estimate_cost(settings.slm_model, 1_000_000, 1_000_000)
    llm_cost = settings.estimate_cost(settings.llm_model, 1_000_000, 1_000_000)
    assert llm_cost > slm_cost > 0.0
