from fastapi.testclient import TestClient

from app.api.main import app


client = TestClient(app)


def test_what_if_calculate_returns_scenario_and_updated_bias():
    response = client.post(
        "/api/what-if/calculate",
        json={"nq_price": 27039, "gex": -50, "vix": 30},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["scenario"] in {"A", "B", "C"}
    assert isinstance(result["bias_score"], int)
    assert result["bias_label"]
    assert result["bias_confidence"] >= 0
    assert result["simulated_nq_price"] == 27039
    assert result["simulated_gex"] == -50
    assert result["simulated_vix"] == 30


def test_what_if_calculate_validates_slider_bounds():
    response = client.post(
        "/api/what-if/calculate",
        json={"nq_price": 27039, "gex": 101, "vix": 30},
    )

    assert response.status_code == 422


def test_gex_sign_changes_gamma_bias_and_scenario():
    positive = client.post(
        "/api/what-if/calculate",
        json={"nq_price": 27039, "gex": 50, "vix": 30},
    ).json()
    negative = client.post(
        "/api/what-if/calculate",
        json={"nq_price": 27039, "gex": -50, "vix": 30},
    ).json()

    assert positive["bias_score"] > negative["bias_score"]
    assert positive["scenario"] == "A"
    assert negative["scenario"] == "B"
