import pytest
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app
from backend.engine.intent_matcher import (
    intent_matcher,
    IntentCandidate,
    compute_candidate_fingerprint
)
from backend.evaluation.intent_evaluator import (
    load_candidates_from_file,
    load_intent_eval_dataset,
    run_intent_threshold_tuning_and_test
)

client = TestClient(app)


def test_intent_matcher_encoding():
    texts = ["Can I reserve seats for the movie?", "What is your return policy?"]
    embeddings = intent_matcher.encode_texts(texts)
    assert embeddings.shape == (2, 384)
    # Norm of L2-normalized vector must be close to 1.0
    for i in range(2):
        norm = np.linalg.norm(embeddings[i])
        assert abs(norm - 1.0) < 1e-4


def test_intent_matcher_positive_match():
    candidates = load_candidates_from_file()
    query = "I would like to buy two tickets for the 8pm cinema screening."
    result = intent_matcher.match(query, candidates, threshold=0.35)

    assert result["matched"] is True
    assert result["best_match"] is not None
    assert result["best_match"]["id"] == "movie_ticket"
    assert result["best_match"]["similarity_score"] > 0.35
    assert "similarity_score" in result["best_match"]
    assert result["status"] == "matched"


def test_intent_matcher_unmatched_abstention():
    candidates = load_candidates_from_file()
    query = "What is the capital city of Australia and its population?"
    result = intent_matcher.match(query, candidates, threshold=0.40)

    # Completely unrelated query must abstain
    assert result["matched"] is False
    assert result["best_match"] is None
    assert result["status"] == "unmatched"
    assert "No confident match" in result["status_message"]
    # Check that candidates are still ranked and scores are preserved
    assert len(result["candidates_ranked"]) == len(candidates)
    assert result["candidates_ranked"][0]["similarity_score"] < 0.40


def test_candidate_caching_behavior():
    candidates = [
        IntentCandidate(id="c1", name="Order Food", description="Deliver pizza and pasta to my address"),
        IntentCandidate(id="c2", name="Book Flight", description="Search airlines and reserve airplane tickets")
    ]
    # First call: computes and populates cache
    res1 = intent_matcher.match("Order a pepperoni pizza", candidates, threshold=0.40)
    assert res1["matched"] is True
    assert res1["best_match"]["id"] == "c1"

    # Second call with same candidates: full cache hit
    res2 = intent_matcher.match("Reserve a flight to Tokyo", candidates, threshold=0.40)
    assert res2["encoding_details"]["cached_candidates_used"] is True
    assert res2["matched"] is True
    assert res2["best_match"]["id"] == "c2"


def test_intent_matcher_edge_cases():
    candidates = load_candidates_from_file()

    # 1. Empty query raises ValueError
    with pytest.raises(ValueError):
        intent_matcher.match("", candidates)

    # 2. Empty candidates returns safe unmatched response
    res_empty_cands = intent_matcher.match("Hello world", [])
    assert res_empty_cands["matched"] is False
    assert res_empty_cands["status"] == "unmatched"

    # 3. Very long input safely handled without error
    long_query = "Please cancel my airline booking " * 50
    res_long = intent_matcher.match(long_query, candidates, threshold=0.30)
    assert res_long["top_candidate"]["id"] == "travel_info"
    assert res_long["matched"] is True
    assert res_long["best_match"]["id"] == "travel_info"


def test_api_intent_endpoints():
    # 1. Default candidates endpoint
    resp_cands = client.get("/api/intent/default-candidates")
    assert resp_cands.status_code == 200
    cands_data = resp_cands.json()
    assert len(cands_data) >= 4
    assert any(c["id"] == "movie_ticket" for c in cands_data)

    # 2. Match endpoint with default candidates
    match_payload = {
        "text": "Someone stole my wallet and credit cards, lock everything!",
        "threshold": 0.35
    }
    resp_match = client.post("/api/intent/match", json=match_payload)
    assert resp_match.status_code == 200
    data = resp_match.json()
    assert data["matched"] is True
    assert data["best_match"]["id"] == "security_concern"
    assert data["best_match"]["similarity_score"] > 0.35

    # 3. Match endpoint with user-customized candidates
    custom_payload = {
        "text": "Where can I adopt a rescued puppy?",
        "candidates": [
            {"id": "pet_adoption", "name": "Pet Adoption", "description": "Adopt rescued dogs, cats, and puppies"},
            {"id": "hardware_store", "name": "Hardware Tools", "description": "Lawn mowers, hammers, and construction tools"}
        ],
        "threshold": 0.35
    }
    resp_custom = client.post("/api/intent/match", json=custom_payload)
    assert resp_custom.status_code == 200
    custom_data = resp_custom.json()
    assert custom_data["matched"] is True
    assert custom_data["best_match"]["id"] == "pet_adoption"

    # 4. Evaluate matcher endpoint
    eval_resp = client.post("/api/intent/evaluate-matcher")
    assert eval_resp.status_code == 200
    eval_data = eval_resp.json()
    assert "threshold_sweep_validation" in eval_data
    assert "test_evaluation_at_selected_threshold" in eval_data
    assert eval_data["test_evaluation_at_selected_threshold"]["accuracy"] > 0.80

    # 5. Export intent evaluation CSV
    export_resp = client.get("/api/export?export_type=csv&target=intent_evaluation")
    assert export_resp.status_code == 200
    assert "text/csv" in export_resp.headers["content-type"]
    assert "Threshold" in export_resp.text
