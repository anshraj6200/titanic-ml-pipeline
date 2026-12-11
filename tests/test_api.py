from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict():
    r = client.post("/predict", json={"pclass": 1, "sex": "female", "age": 29, "fare": 211.3,
                                      "cabin": "B5", "embarked": "S"})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["survival_probability"] <= 1 and body["survived"] is True


def test_predict_validation():
    assert client.post("/predict", json={"pclass": 4, "sex": "male"}).status_code == 422
    assert client.post("/predict", json={"pclass": 1, "sex": "x"}).status_code == 422


def test_batch_and_metrics():
    r = client.post("/predict/batch", json=[{"pclass": 3, "sex": "male"}] * 3)
    assert r.status_code == 200 and len(r.json()) == 3
    assert client.get("/metrics").json()["selected_model"]
