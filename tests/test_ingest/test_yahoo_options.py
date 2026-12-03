from app.ingest.yahoo_options import calculate_gamma


def test_calculate_gamma():
    # S=7500, K=7500, T=1/365, IV=0.15
    g = calculate_gamma(spot=7500.0, strike=7500.0, time_to_exp=1.0/365.0, iv=0.15)
    assert g > 0.0
    # Far out of the money has near-zero gamma
    g_otm = calculate_gamma(spot=7500.0, strike=6000.0, time_to_exp=1.0/365.0, iv=0.15)
    assert g_otm < g
