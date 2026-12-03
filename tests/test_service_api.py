"""Tests for the prediction service and the HTTP API."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from admit_guide.service import AdmitService, Profile, bucket


@pytest.fixture(scope="module")
def service():
    return AdmitService()


@pytest.fixture(scope="module")
def client():
    from admit_guide.api import app

    return TestClient(app)


@pytest.fixture(scope="module")
def uf(service):
    return int(service.universities.set_index("name").loc["University of Florida", "unitid"])


def test_probability_in_range_with_factors(service, uf):
    result = service.predict(Profile(), uf)
    assert 0 < result["admit_probability"] < 1
    assert result["category"] in {"Reach", "Target", "Safer"}
    assert len(result["factors"]) == 6
    assert result["offers_field"]


def test_stronger_profile_gets_higher_chance(service, uf):
    weak = service.predict(Profile(gre=300, gpa=3.0), uf)["admit_probability"]
    strong = service.predict(Profile(gre=332, gpa=3.9, research_pubs=2, lor_strength=5), uf)[
        "admit_probability"
    ]
    assert strong > weak


def test_more_selective_school_is_harder(service, uf):
    mit = int(
        service.universities.set_index("name").loc[
            "Massachusetts Institute of Technology", "unitid"
        ]
    )
    p = Profile(gre=325, gpa=3.7)
    assert (
        service.predict(p, mit)["admit_probability"] < service.predict(p, uf)["admit_probability"]
    )


def test_ielts_is_converted_and_required_for_international():
    assert Profile(is_international=True, ielts=7.0).english_score() == 98
    with pytest.raises(ValueError):
        Profile(is_international=True).validate()


def test_recommend_buckets_and_filters(service):
    df = service.recommend(Profile(field="Data Science"), states=["CA", "TX"])
    assert set(df["state"]) <= {"CA", "TX"}
    assert df["admit_probability"].is_monotonic_increasing
    assert (df["category"] == df["admit_probability"].map(bucket)).all()


def test_program_search(service):
    df = service.search_programs("biomedical engineering", Profile(field="Engineering"))
    assert not df.empty
    assert df["program"].str.contains("Biomedical", case=False).any()
    assert "admit_probability" in df
    with pytest.raises(ValueError):
        service.search_programs("  ")


def test_api_health_and_predict(client, uf):
    assert client.get("/api/health").json()["universities"] == 270
    r = client.post("/api/predict", json={"profile": {"gre": 320, "gpa": 3.6}, "unitid": uf})
    assert r.status_code == 200
    assert 0 < r.json()["admit_probability"] < 1


def test_api_validates_input(client, uf):
    bad_gre = client.post("/api/predict", json={"profile": {"gre": 400}, "unitid": uf})
    assert bad_gre.status_code == 422
    no_english = client.post(
        "/api/predict", json={"profile": {"is_international": True}, "unitid": uf}
    )
    assert no_english.status_code == 422
    unknown = client.post("/api/predict", json={"profile": {}, "unitid": -5})
    assert unknown.status_code == 422


def test_api_recommend_and_programs(client):
    r = client.post("/api/recommend", json={"profile": {"field": "Business"}, "control": "Public"})
    body = r.json()
    assert r.status_code == 200 and body["count"] > 0
    assert {s["control"] for s in body["schools"]} == {"Public"}
    p = client.post("/api/programs", json={"query": "public health", "top": 5})
    assert p.status_code == 200 and p.json()["count"] <= 5


def test_metrics_exposed(client, uf):
    client.post("/api/predict", json={"profile": {}, "unitid": uf})
    text = client.get("/metrics").text
    assert "admitguide_requests_total" in text
    assert "admitguide_predicted_probability" in text


def test_ui_mounted(client):
    assert client.get("/").status_code == 200


def test_records_are_json_safe(service):
    from admit_guide.service import as_records

    rows = as_records(pd.DataFrame({"a": [1.0, float("nan")]}))
    assert rows[1]["a"] is None
