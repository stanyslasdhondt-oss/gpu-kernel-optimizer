import pandas as pd
import pytest
from fastapi.testclient import TestClient

from main import app
from predict import predict_runtime


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as api:
        yield api


def test_predict(client, configs):
    response = client.post("/predict", json=configs[0])
    assert response.status_code == 200, response.text
    runtime = predict_runtime(pd.DataFrame(configs[:1]))[0]
    assert response.json() == {"predicted_runtime": round(float(runtime), 4)}


@pytest.mark.parametrize("field, value", [("MWG", 999), ("SA", 2), ("KWI", "hello")])
def test_invalid_feature(client, configs, field, value):
    config = {**configs[0], field: value}
    response = client.post("/predict", json=config)
    assert response.status_code == 422
    assert any(error["loc"][-1] == field for error in response.json()["detail"])


def test_missing_feature(client, configs):
    del configs[0]["NWG"]
    assert client.post("/predict", json=configs[0]).status_code == 422


@pytest.mark.parametrize("options, expected", [({}, 5), ({"budget": 2}, 2)])
def test_optimize_endpoint(client, configs, options, expected):
    payload = {"configurations": configs, **options}
    response = client.post("/optimize", json=payload)
    assert response.status_code == 200, response.text
    rows = response.json()
    assert isinstance(rows, list)
    assert len(rows) == expected

    # Rank before rounding so close predictions keep their correct order.
    times = predict_runtime(pd.DataFrame(configs))
    fastest = sorted(range(len(configs)), key=lambda i: times[i])[:expected]
    for row, i in zip(rows, fastest):
        assert row == {**configs[i], "predicted_runtime": round(float(times[i]), 4)}


def test_invalid_nested_config(client, configs):
    configs[1]["SB"] = 3
    response = client.post("/optimize", json={"configurations": configs})
    assert response.status_code == 422


def test_invalid_budget_type(client, configs):
    payload = {"configurations": configs, "budget": "hello"}
    assert client.post("/optimize", json=payload).status_code == 422
