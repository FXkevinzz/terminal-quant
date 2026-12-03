from app.ingest.cme_client import calculate_max_pain


def test_calculate_max_pain():
    strikes = [7400.0, 7500.0, 7600.0]
    call_ois = [100, 500, 2000]
    put_ois = [2000, 500, 100]
    mp = calculate_max_pain(strikes, call_ois, put_ois)
    assert mp == 7500.0
