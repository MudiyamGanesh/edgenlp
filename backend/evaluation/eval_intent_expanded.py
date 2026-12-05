"""Expanded Intent-Matching Benchmark Generation and Evaluation (120 samples, 10 categories).

Experiment ID: EXP-REQ-02
Evaluates open-domain semantic intent matching using sentence-transformers/all-MiniLM-L6-v2.
- 10 semantically distinct candidate categories.
- Exactly 120 examples (60 validation, 60 held-out test).
- In-domain (80 examples: 40 val, 40 test; 4 per category in each split)
- Out-of-scope (40 examples: 20 val, 20 test labeled as __unmatched__)
- Strict split isolation: Threshold tuned ONLY on validation split, evaluated once on frozen test split.
- Compares default threshold (0.30) against validation-selected optimal threshold.

Outputs:
- data/intent_matching_eval_expanded.json
- data/intent_matching_eval_expanded_validation.json
- data/intent_matching_eval_expanded_test.json
- results/eval_intent_expanded.json
- results/eval_intent_expanded.csv
- research/INTENT_BENCHMARK_CARD.md
"""

import json
import time
import csv
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)

from backend.config import DATA_DIR, RESULTS_DIR, PROJECT_ROOT
from backend.engine.intent_matcher import IntentCandidate, intent_matcher

# 10 Semantically Distinct Categories
CANDIDATE_DEFINITIONS = [
    {
        "id": "movie_ticket",
        "name": "Book a movie ticket",
        "description": "Reserve or purchase cinema tickets, check movie showtimes, and select theater seating."
    },
    {
        "id": "travel_info",
        "name": "Ask for travel information",
        "description": "Inquire about flight departures, hotel reservations, train schedules, travel itineraries, and tourist attractions."
    },
    {
        "id": "security_concern",
        "name": "Report a security concern",
        "description": "Report suspicious account activity, freeze credit cards, change compromised passwords, or report a lost mobile device."
    },
    {
        "id": "refund_request",
        "name": "Request a refund",
        "description": "Dispute an unexpected credit card charge, return a purchased product, or request reimbursement."
    },
    {
        "id": "store_hours",
        "name": "Inquire about store hours",
        "description": "Check physical store opening times, operating hours, office location address, and holiday schedules."
    },
    {
        "id": "technical_support",
        "name": "Technical support",
        "description": "Troubleshoot software crashes, internet connectivity issues, driver errors, system bugs, and hardware malfunction."
    },
    {
        "id": "billing_inquiry",
        "name": "Billing and invoice inquiry",
        "description": "Check account balance statements, review recurring subscription fees, update payment cards, and clarify unexpected invoice charges."
    },
    {
        "id": "restaurant_reservation",
        "name": "Restaurant reservation",
        "description": "Reserve a dining table, inquire about food menus, check dietary allergen accommodations, and modify seating times."
    },
    {
        "id": "package_tracking",
        "name": "Track package delivery",
        "description": "Track parcel shipment progress, find courier tracking numbers, report lost postal packages, and update delivery address."
    },
    {
        "id": "appointment_scheduling",
        "name": "Schedule an appointment",
        "description": "Book doctor or dental appointments, schedule professional consultations, reschedule service visits, and set calendar reminders."
    }
]

# 60 Validation Examples (40 in-domain, 20 out-of-scope)
VALIDATION_SAMPLES = [
    # movie_ticket (4)
    {"id": "val-movie-01", "split": "validation", "text": "Can I reserve two seats for the evening screening of the new sci-fi film?", "expected_intent": "movie_ticket"},
    {"id": "val-movie-02", "split": "validation", "text": "What time does the cinema start playing the Saturday matinee?", "expected_intent": "movie_ticket"},
    {"id": "val-movie-03", "split": "validation", "text": "Are there front row seats available for the 3D premiere tonight?", "expected_intent": "movie_ticket"},
    {"id": "val-movie-04", "split": "validation", "text": "I would like to buy a student ticket for the documentary showing at 6 PM.", "expected_intent": "movie_ticket"},
    # travel_info (4)
    {"id": "val-travel-01", "split": "validation", "text": "Is flight AA402 from Chicago to Miami on schedule today?", "expected_intent": "travel_info"},
    {"id": "val-travel-02", "split": "validation", "text": "Are there any affordable hotel rooms available near downtown Seattle?", "expected_intent": "travel_info"},
    {"id": "val-travel-03", "split": "validation", "text": "What is the fastest train route from Tokyo to Kyoto tomorrow morning?", "expected_intent": "travel_info"},
    {"id": "val-travel-04", "split": "validation", "text": "Do I need an international transit visa for a layover in Frankfurt?", "expected_intent": "travel_info"},
    # security_concern (4)
    {"id": "val-sec-01", "split": "validation", "text": "I lost my phone and someone may have accessed my mobile banking.", "expected_intent": "security_concern"},
    {"id": "val-sec-02", "split": "validation", "text": "Please block my debit card immediately because of an unauthorized transaction.", "expected_intent": "security_concern"},
    {"id": "val-sec-03", "split": "validation", "text": "I received an alert that my account was logged in from an unfamiliar country.", "expected_intent": "security_concern"},
    {"id": "val-sec-04", "split": "validation", "text": "How can I enable two-factor authentication to secure my profile?", "expected_intent": "security_concern"},
    # refund_request (4)
    {"id": "val-ref-01", "split": "validation", "text": "I was charged twice for my subscription and I want my money refunded.", "expected_intent": "refund_request"},
    {"id": "val-ref-02", "split": "validation", "text": "How do I return a damaged jacket and receive reimbursement?", "expected_intent": "refund_request"},
    {"id": "val-ref-03", "split": "validation", "text": "The service I paid for was never delivered, please process a full refund.", "expected_intent": "refund_request"},
    {"id": "val-ref-04", "split": "validation", "text": "Where do I submit a formal chargeback request for a defective product?", "expected_intent": "refund_request"},
    # store_hours (4)
    {"id": "val-store-01", "split": "validation", "text": "What time does your supermarket close on Sunday evenings?", "expected_intent": "store_hours"},
    {"id": "val-store-02", "split": "validation", "text": "Is your downtown retail branch open on Memorial Day?", "expected_intent": "store_hours"},
    {"id": "val-store-03", "split": "validation", "text": "What are the holiday opening hours for the customer pickup center?", "expected_intent": "store_hours"},
    {"id": "val-store-04", "split": "validation", "text": "Are you open 24 hours during the holiday shopping weekend?", "expected_intent": "store_hours"},
    # technical_support (4)
    {"id": "val-tech-01", "split": "validation", "text": "My desktop application keeps freezing with error code 0x80040154.", "expected_intent": "technical_support"},
    {"id": "val-tech-02", "split": "validation", "text": "The latest software patch caused my display driver to crash repeatedly.", "expected_intent": "technical_support"},
    {"id": "val-tech-03", "split": "validation", "text": "I cannot connect to the local database server after updating Windows.", "expected_intent": "technical_support"},
    {"id": "val-tech-04", "split": "validation", "text": "My wireless network adapter stops responding every ten minutes.", "expected_intent": "technical_support"},
    # billing_inquiry (4)
    {"id": "val-bill-01", "split": "validation", "text": "Why was my monthly bill higher than the agreed promotional rate?", "expected_intent": "billing_inquiry"},
    {"id": "val-bill-02", "split": "validation", "text": "Where can I download the PDF tax receipt for last month's statement?", "expected_intent": "billing_inquiry"},
    {"id": "val-bill-03", "split": "validation", "text": "I need to update the expiration date on my autopay credit card.", "expected_intent": "billing_inquiry"},
    {"id": "val-bill-04", "split": "validation", "text": "Can you explain the breakdown of recurring subscription charges on my account?", "expected_intent": "billing_inquiry"},
    # restaurant_reservation (4)
    {"id": "val-rest-01", "split": "validation", "text": "I would like to book a table for four people this Friday at 7:30 PM.", "expected_intent": "restaurant_reservation"},
    {"id": "val-rest-02", "split": "validation", "text": "Do you have gluten-free and vegan dinner options available on the menu?", "expected_intent": "restaurant_reservation"},
    {"id": "val-rest-03", "split": "validation", "text": "Can we reserve outdoor patio seating for an anniversary dinner?", "expected_intent": "restaurant_reservation"},
    {"id": "val-rest-04", "split": "validation", "text": "Please move our existing dinner booking from 6 PM to 8 PM tonight.", "expected_intent": "restaurant_reservation"},
    # package_tracking (4)
    {"id": "val-pkg-01", "split": "validation", "text": "Where is my parcel right now? The tracking number is 9400100020.", "expected_intent": "package_tracking"},
    {"id": "val-pkg-02", "split": "validation", "text": "The courier marked my delivery as completed but I never received the box.", "expected_intent": "package_tracking"},
    {"id": "val-pkg-03", "split": "validation", "text": "Can I redirect my incoming package to a nearby pickup locker?", "expected_intent": "package_tracking"},
    {"id": "val-pkg-04", "split": "validation", "text": "When is the estimated delivery date for my express ground shipment?", "expected_intent": "package_tracking"},
    # appointment_scheduling (4)
    {"id": "val-app-01", "split": "validation", "text": "I need to schedule an annual routine dental cleaning for next Tuesday.", "expected_intent": "appointment_scheduling"},
    {"id": "val-app-02", "split": "validation", "text": "Can I reschedule my dermatologist consultation to next Thursday afternoon?", "expected_intent": "appointment_scheduling"},
    {"id": "val-app-03", "split": "validation", "text": "Do you have any open morning appointment slots with Dr. Evans this week?", "expected_intent": "appointment_scheduling"},
    {"id": "val-app-04", "split": "validation", "text": "Please cancel my therapy appointment scheduled for tomorrow morning.", "expected_intent": "appointment_scheduling"},
    # out-of-scope (20)
    {"id": "val-oos-01", "split": "validation", "text": "What is the boiling point of liquid nitrogen at sea level?", "expected_intent": "__unmatched__"},
    {"id": "val-oos-02", "split": "validation", "text": "Can you give me a simple recipe for banana bread with walnuts?", "expected_intent": "__unmatched__"},
    {"id": "val-oos-03", "split": "validation", "text": "Solve the quadratic equation x squared minus four equals zero.", "expected_intent": "__unmatched__"},
    {"id": "val-oos-04", "split": "validation", "text": "Tell me a humorous joke about computer programmers and coffee.", "expected_intent": "__unmatched__"},
    {"id": "val-oos-05", "split": "validation", "text": "Who won the FIFA World Cup final in nineteen ninety eight?", "expected_intent": "__unmatched__"},
    {"id": "val-oos-06", "split": "validation", "text": "How many moons does the planet Jupiter currently have in orbit?", "expected_intent": "__unmatched__"},
    {"id": "val-oos-07", "split": "validation", "text": "Write a short poem about autumn leaves blowing in the wind.", "expected_intent": "__unmatched__"},
    {"id": "val-oos-08", "split": "validation", "text": "What causes the aurora borealis to appear in northern skies?", "expected_intent": "__unmatched__"},
    {"id": "val-oos-09", "split": "validation", "text": "Explain the concept of quantum entanglement in simple terms.", "expected_intent": "__unmatched__"},
    {"id": "val-oos-10", "split": "validation", "text": "How often should I water a fiddle leaf fig indoor plant?", "expected_intent": "__unmatched__"},
    {"id": "val-oos-11", "split": "validation", "text": "What are the rules of the offside penalty in professional hockey?", "expected_intent": "__unmatched__"},
    {"id": "val-oos-12", "split": "validation", "text": "Who wrote the novel Pride and Prejudice in the nineteenth century?", "expected_intent": "__unmatched__"},
    {"id": "val-oos-13", "split": "validation", "text": "What is the chemical composition of ordinary table sugar?", "expected_intent": "__unmatched__"},
    {"id": "val-oos-14", "split": "validation", "text": "Which country has the longest coastline in the world?", "expected_intent": "__unmatched__"},
    {"id": "val-oos-15", "split": "validation", "text": "How do photosynthesis and cellular respiration differ in plants?", "expected_intent": "__unmatched__"},
    {"id": "val-oos-16", "split": "validation", "text": "Translate the phrase good morning into classical Latin.", "expected_intent": "__unmatched__"},
    {"id": "val-oos-17", "split": "validation", "text": "What is the speed of sound traveling through room temperature air?", "expected_intent": "__unmatched__"},
    {"id": "val-oos-18", "split": "validation", "text": "What are the primary differences between deductive and inductive logic?", "expected_intent": "__unmatched__"},
    {"id": "val-oos-19", "split": "validation", "text": "How do seismologists calculate the epicenter of an earthquake?", "expected_intent": "__unmatched__"},
    {"id": "val-oos-20", "split": "validation", "text": "Can you recommend five classic jazz albums from the nineteen fifties?", "expected_intent": "__unmatched__"}
]

# 60 Held-out Test Examples (40 in-domain, 20 out-of-scope)
TEST_SAMPLES = [
    # movie_ticket (4)
    {"id": "test-movie-01", "split": "test", "text": "I want to purchase three tickets for the IMAX screening tonight.", "expected_intent": "movie_ticket"},
    {"id": "test-movie-02", "split": "test", "text": "Show me available showtimes for the animated feature this afternoon.", "expected_intent": "movie_ticket"},
    {"id": "test-movie-03", "split": "test", "text": "Can I pick VIP balcony seats for the late night film showing?", "expected_intent": "movie_ticket"},
    {"id": "test-movie-04", "split": "test", "text": "Is there a discount code available for senior movie admission tickets?", "expected_intent": "movie_ticket"},
    # travel_info (4)
    {"id": "test-travel-01", "split": "test", "text": "What is the high-speed rail timetable from Paris to Lyon?", "expected_intent": "travel_info"},
    {"id": "test-travel-02", "split": "test", "text": "Can you check my international flight booking confirmation code?", "expected_intent": "travel_info"},
    {"id": "test-travel-03", "split": "test", "text": "What are the top historical landmarks to visit in Rome in three days?", "expected_intent": "travel_info"},
    {"id": "test-travel-04", "split": "test", "text": "Does the airport shuttle run from Terminal 2 to the hotel zone?", "expected_intent": "travel_info"},
    # security_concern (4)
    {"id": "test-sec-01", "split": "test", "text": "There is a suspicious sign-in attempt from an unknown IP address on my profile.", "expected_intent": "security_concern"},
    {"id": "test-sec-02", "split": "test", "text": "Lock all access to my account right away because someone stole my credentials.", "expected_intent": "security_concern"},
    {"id": "test-sec-03", "split": "test", "text": "I suspect my email has been compromised and need to force a password reset.", "expected_intent": "security_concern"},
    {"id": "test-sec-04", "split": "test", "text": "My wallet was stolen with my credit cards inside, please freeze them now.", "expected_intent": "security_concern"},
    # refund_request (4)
    {"id": "test-ref-01", "split": "test", "text": "The item I received was broken and I need a complete refund.", "expected_intent": "refund_request"},
    {"id": "test-ref-02", "split": "test", "text": "Cancel my order and return the funds directly to my checking account.", "expected_intent": "refund_request"},
    {"id": "test-ref-03", "split": "test", "text": "I was billed for an annual plan after cancelling during the trial period.", "expected_intent": "refund_request"},
    {"id": "test-ref-04", "split": "test", "text": "What is the return policy window to receive money back on electronics?", "expected_intent": "refund_request"},
    # store_hours (4)
    {"id": "test-store-01", "split": "test", "text": "Are you open for customer visits on national holidays?", "expected_intent": "store_hours"},
    {"id": "test-store-02", "split": "test", "text": "When does the customer service desk open tomorrow morning?", "expected_intent": "store_hours"},
    {"id": "test-store-03", "split": "test", "text": "What time do doors close at your uptown flagship location on Fridays?", "expected_intent": "store_hours"},
    {"id": "test-store-04", "split": "test", "text": "Is the drive-through pharmacy open during evening hours?", "expected_intent": "store_hours"},
    # technical_support (4)
    {"id": "test-tech-01", "split": "test", "text": "The mobile app keeps crashing immediately after the splash screen loads.", "expected_intent": "technical_support"},
    {"id": "test-tech-02", "split": "test", "text": "How do I fix a blue screen error mentioning memory management on boot?", "expected_intent": "technical_support"},
    {"id": "test-tech-03", "split": "test", "text": "My bluetooth headset connects to the laptop but no audio plays.", "expected_intent": "technical_support"},
    {"id": "test-tech-04", "split": "test", "text": "The system reports a fatal socket timeout error when sending data.", "expected_intent": "technical_support"},
    # billing_inquiry (4)
    {"id": "test-bill-01", "split": "test", "text": "There is an unfamiliar twenty dollar service fee on my monthly invoice.", "expected_intent": "billing_inquiry"},
    {"id": "test-bill-02", "split": "test", "text": "Can I split my outstanding balance across two different credit cards?", "expected_intent": "billing_inquiry"},
    {"id": "test-bill-03", "split": "test", "text": "Where can I view past payment transactions and billing statements online?", "expected_intent": "billing_inquiry"},
    {"id": "test-bill-04", "split": "test", "text": "How do I change my billing cycle from annual to quarterly payments?", "expected_intent": "billing_inquiry"},
    # restaurant_reservation (4)
    {"id": "test-rest-01", "split": "test", "text": "Can I reserve a private dining room for a party of eight on Saturday?", "expected_intent": "restaurant_reservation"},
    {"id": "test-rest-02", "split": "test", "text": "Do you accept walk-in guests or are dinner reservations strictly required?", "expected_intent": "restaurant_reservation"},
    {"id": "test-rest-03", "split": "test", "text": "We need a quiet corner table reserved for two guests at 7:00 PM.", "expected_intent": "restaurant_reservation"},
    {"id": "test-rest-04", "split": "test", "text": "Please confirm whether the tasting menu can accommodate a severe nut allergy.", "expected_intent": "restaurant_reservation"},
    # package_tracking (4)
    {"id": "test-pkg-01", "split": "test", "text": "Can you provide the current GPS location scan for package 1Z99999999?", "expected_intent": "package_tracking"},
    {"id": "test-pkg-02", "split": "test", "text": "My parcel delivery status says in transit for the past four days.", "expected_intent": "package_tracking"},
    {"id": "test-pkg-03", "split": "test", "text": "How can I request that the mail carrier hold my package at the post office?", "expected_intent": "package_tracking"},
    {"id": "test-pkg-04", "split": "test", "text": "The courier delivered my package to the wrong apartment building address.", "expected_intent": "package_tracking"},
    # appointment_scheduling (4)
    {"id": "test-app-01", "split": "test", "text": "I would like to book a comprehensive eye examination for Friday morning.", "expected_intent": "appointment_scheduling"},
    {"id": "test-app-02", "split": "test", "text": "Can I move my automotive maintenance service appointment to next Monday?", "expected_intent": "appointment_scheduling"},
    {"id": "test-app-03", "split": "test", "text": "Is there any availability for an urgent physical therapy consultation today?", "expected_intent": "appointment_scheduling"},
    {"id": "test-app-04", "split": "test", "text": "Please confirm my scheduled haircut appointment for Saturday at 3 PM.", "expected_intent": "appointment_scheduling"},
    # out-of-scope (20)
    {"id": "test-oos-01", "split": "test", "text": "How many light years away is the Andromeda galaxy from our solar system?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-02", "split": "test", "text": "Write a short haiku about spring cherry blossoms in Kyoto gardens.", "expected_intent": "__unmatched__"},
    {"id": "test-oos-03", "split": "test", "text": "What are the standard rules of chess regarding the en passant pawn capture?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-04", "split": "test", "text": "Explain the biological difference between mitosis and meiosis division.", "expected_intent": "__unmatched__"},
    {"id": "test-oos-05", "split": "test", "text": "What was the historical origin and date of the first Olympic games?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-06", "split": "test", "text": "How do solar panels convert sunlight into usable alternating current?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-07", "split": "test", "text": "Who composed the musical soundtrack for the film Interstellar?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-08", "split": "test", "text": "What is the average lifespan of a wild sea turtle in the Pacific?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-09", "split": "test", "text": "Explain how Dijkstra's algorithm finds the shortest path in a graph.", "expected_intent": "__unmatched__"},
    {"id": "test-oos-10", "split": "test", "text": "What ingredients do I need to make authentic Neapolitan pizza dough?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-11", "split": "test", "text": "Which chemical element has the highest electrical conductivity at room temperature?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-12", "split": "test", "text": "What was the significance of the Rosetta Stone in deciphering hieroglyphs?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-13", "split": "test", "text": "How does aerodynamic lift generate upward force on commercial aircraft wings?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-14", "split": "test", "text": "Can you summarize the plot of Shakespeare's tragedy Hamlet?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-15", "split": "test", "text": "What is the difference between supervised and unsupervised machine learning?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-16", "split": "test", "text": "How do ocean tides respond to the gravitational pull of the moon?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-17", "split": "test", "text": "What are the health benefits of drinking green tea every morning?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-18", "split": "test", "text": "How does the James Webb Space Telescope capture infrared deep field images?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-19", "split": "test", "text": "What is the historical timeline of the fall of the Western Roman Empire?", "expected_intent": "__unmatched__"},
    {"id": "test-oos-20", "split": "test", "text": "Can you explain how blockchain proof of work consensus operates?", "expected_intent": "__unmatched__"}
]


def generate_and_save_benchmark_datasets():
    """Save the expanded benchmark files."""
    all_samples = VALIDATION_SAMPLES + TEST_SAMPLES
    assert len(all_samples) == 120, f"Expected 120 samples, got {len(all_samples)}"
    assert len(VALIDATION_SAMPLES) == 60, f"Expected 60 validation samples, got {len(VALIDATION_SAMPLES)}"
    assert len(TEST_SAMPLES) == 60, f"Expected 60 test samples, got {len(TEST_SAMPLES)}"

    # 1. Full 120-sample dataset
    p_full = DATA_DIR / "intent_matching_eval_expanded.json"
    with open(p_full, "w", encoding="utf-8") as f:
        json.dump(all_samples, f, indent=2)
    print(f"Saved: {p_full} (120 samples)")

    # 2. Validation split only
    p_val = DATA_DIR / "intent_matching_eval_expanded_validation.json"
    with open(p_val, "w", encoding="utf-8") as f:
        json.dump(VALIDATION_SAMPLES, f, indent=2)
    print(f"Saved: {p_val} (60 samples)")

    # 3. Test split only
    p_test = DATA_DIR / "intent_matching_eval_expanded_test.json"
    with open(p_test, "w", encoding="utf-8") as f:
        json.dump(TEST_SAMPLES, f, indent=2)
    print(f"Saved: {p_test} (60 samples)")


def evaluate_split_at_threshold(
    samples: List[Dict[str, Any]],
    candidates: List[IntentCandidate],
    threshold: float
) -> Dict[str, Any]:
    y_true = []
    y_pred = []
    top_scores = []
    predictions_log = []

    for item in samples:
        text = item["text"]
        true_label = item["expected_intent"]
        y_true.append(true_label)

        match_res = intent_matcher.match(text, candidates, threshold=threshold)
        top_cand = match_res["top_candidate"]
        top_score = top_cand["similarity_score"] if top_cand else 0.0
        top_scores.append(top_score)

        if match_res["matched"] and match_res["best_match"]:
            pred_label = match_res["best_match"]["id"]
        else:
            pred_label = "__unmatched__"

        y_pred.append(pred_label)
        predictions_log.append({
            "id": item["id"],
            "text": text,
            "true_label": true_label,
            "pred_label": pred_label,
            "top_candidate": top_cand["id"] if top_cand else None,
            "top_similarity": top_score,
            "meets_threshold": bool(top_score >= threshold),
            "correct": bool(true_label == pred_label)
        })

    total = len(samples)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # Abstention and out-of-scope metrics
    abstained = [p == "__unmatched__" for p in y_pred]
    is_oos = [yt == "__unmatched__" for yt in y_true]
    is_in_domain = [not o for o in is_oos]

    # False acceptance of OOS (OOS sample accepted as in-domain intent)
    false_acceptance_oos = sum(1 for yt, yp in zip(y_true, y_pred) if yt == "__unmatched__" and yp != "__unmatched__")
    total_oos = sum(1 for o in is_oos if o)
    false_acceptance_oos_rate = round(false_acceptance_oos / total_oos, 4) if total_oos > 0 else 0.0

    # False rejection of in-domain (in-domain sample rejected as __unmatched__)
    false_rejection_in_domain = sum(1 for yt, yp in zip(y_true, y_pred) if yt != "__unmatched__" and yp == "__unmatched__")
    total_in_domain = sum(1 for d in is_in_domain if d)
    false_rejection_in_domain_rate = round(false_rejection_in_domain / total_in_domain, 4) if total_in_domain > 0 else 0.0

    # OOS precision and recall
    oos_correctly_rejected = sum(1 for yt, yp in zip(y_true, y_pred) if yt == "__unmatched__" and yp == "__unmatched__")
    total_predicted_oos = sum(1 for yp in y_pred if yp == "__unmatched__")

    abstention_precision = round(oos_correctly_rejected / total_predicted_oos, 4) if total_predicted_oos > 0 else 1.0
    abstention_recall = round(oos_correctly_rejected / total_oos, 4) if total_oos > 0 else 1.0

    # Labels and Confusion Matrix
    unique_labels = sorted(list(set(y_true + y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=unique_labels).tolist()

    # Per-category precision and recall
    per_cat = {}
    for lbl in unique_labels:
        p_c = float(precision_score(y_true, y_pred, labels=[lbl], average="macro", zero_division=0))
        r_c = float(recall_score(y_true, y_pred, labels=[lbl], average="macro", zero_division=0))
        f_c = float(f1_score(y_true, y_pred, labels=[lbl], average="macro", zero_division=0))
        supp = y_true.count(lbl)
        per_cat[lbl] = {
            "precision": round(p_c, 4),
            "recall": round(r_c, 4),
            "f1": round(f_c, 4),
            "support": supp
        }

    return {
        "threshold": round(threshold, 2),
        "sample_count": total,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "abstention_metrics": {
            "abstained_count": sum(abstained),
            "abstention_rate": round(sum(abstained) / total, 4),
            "abstention_precision": abstention_precision,
            "abstention_recall": abstention_recall,
            "false_acceptance_oos_count": false_acceptance_oos,
            "false_acceptance_oos_rate": false_acceptance_oos_rate,
            "false_rejection_in_domain_count": false_rejection_in_domain,
            "false_rejection_in_domain_rate": false_rejection_in_domain_rate,
            "total_oos": total_oos,
            "total_in_domain": total_in_domain
        },
        "per_category": per_cat,
        "confusion_matrix": {
            "labels": unique_labels,
            "matrix": cm
        },
        "predictions": predictions_log
    }


def run_expanded_intent_benchmark():
    print("=== EXP-REQ-02: Expanded Intent-Matching Benchmark (120 samples, 10 categories) ===")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    generate_and_save_benchmark_datasets()

    candidates = [
        IntentCandidate(id=c["id"], name=c["name"], description=c["description"])
        for c in CANDIDATE_DEFINITIONS
    ]
    print(f"Loaded {len(candidates)} candidate categories across diverse domains.")

    # Threshold sweep on VALIDATION split ONLY
    threshold_candidates = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    print("\n--- Sweeping Thresholds on Validation Split (60 samples) ONLY ---")
    val_sweep_results = []
    best_thresh = 0.30
    best_val_f1 = -1.0

    for th in threshold_candidates:
        res = evaluate_split_at_threshold(VALIDATION_SAMPLES, candidates, threshold=th)
        val_sweep_results.append({
            "threshold": th,
            "accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "abstention_rate": res["abstention_metrics"]["abstention_rate"],
            "false_acceptance_oos_rate": res["abstention_metrics"]["false_acceptance_oos_rate"],
            "false_rejection_in_domain_rate": res["abstention_metrics"]["false_rejection_in_domain_rate"]
        })
        print(f"Val Thresh {th:.2f}: Acc={res['accuracy']*100:.1f}%, Macro-F1={res['macro_f1']:.4f}, False Accept OOS={res['abstention_metrics']['false_acceptance_oos_rate']*100:.1f}%, False Reject In-Domain={res['abstention_metrics']['false_rejection_in_domain_rate']*100:.1f}%")

        if res["macro_f1"] > best_val_f1:
            best_val_f1 = res["macro_f1"]
            best_thresh = th

    print(f"\nOptimal Threshold Selected on Validation Data: {best_thresh:.2f} (Val Macro-F1: {best_val_f1:.4f})")

    # Evaluate FROZEN threshold on Held-out TEST split (60 samples) exactly ONCE
    print(f"\n--- Evaluating Frozen Selected Threshold ({best_thresh:.2f}) on Held-Out Test Split (60 samples) ---")
    test_selected_eval = evaluate_split_at_threshold(TEST_SAMPLES, candidates, threshold=best_thresh)
    print(f"Test @ Selected Thresh ({best_thresh:.2f}): Accuracy={test_selected_eval['accuracy']*100:.2f}%, Macro-F1={test_selected_eval['macro_f1']:.4f}")
    print(f"OOS False Acceptance: {test_selected_eval['abstention_metrics']['false_acceptance_oos_count']}/{test_selected_eval['abstention_metrics']['total_oos']} ({test_selected_eval['abstention_metrics']['false_acceptance_oos_rate']*100:.1f}%)")
    print(f"In-Domain False Rejection: {test_selected_eval['abstention_metrics']['false_rejection_in_domain_count']}/{test_selected_eval['abstention_metrics']['total_in_domain']} ({test_selected_eval['abstention_metrics']['false_rejection_in_domain_rate']*100:.1f}%)")

    # Also evaluate Baseline Threshold 0.30 on Held-out TEST split for direct comparison
    print(f"\n--- Evaluating Baseline Threshold (0.30) on Held-Out Test Split for Comparison ---")
    test_baseline_eval = evaluate_split_at_threshold(TEST_SAMPLES, candidates, threshold=0.30)
    print(f"Test @ Baseline Thresh (0.30): Accuracy={test_baseline_eval['accuracy']*100:.2f}%, Macro-F1={test_baseline_eval['macro_f1']:.4f}")

    # Full report dictionary
    report = {
        "experiment_id": "EXP-REQ-02",
        "title": "Expanded Intent-Matching Benchmark Evaluation (120 samples, 10 categories)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_id": "sentence-transformers/all-MiniLM-L6-v2",
        "benchmark_design": {
            "total_samples": 120,
            "validation_samples": len(VALIDATION_SAMPLES),
            "test_samples": len(TEST_SAMPLES),
            "categories_count": len(CANDIDATE_DEFINITIONS),
            "categories": [c["id"] for c in CANDIDATE_DEFINITIONS],
            "split_policy": "Strict isolation: Validation split exclusively used for threshold sweep; test split evaluated once with frozen threshold."
        },
        "threshold_selection_validation_sweep": val_sweep_results,
        "selected_threshold_from_validation": best_thresh,
        "selected_threshold_validation_f1": best_val_f1,
        "test_results_selected_threshold": test_selected_eval,
        "test_results_baseline_threshold_030": test_baseline_eval,
        "threshold_comparison": {
            "baseline_threshold": 0.30,
            "selected_threshold": best_thresh,
            "accuracy_delta_pp": round((test_selected_eval["accuracy"] - test_baseline_eval["accuracy"]) * 100, 2),
            "macro_f1_delta": round(test_selected_eval["macro_f1"] - test_baseline_eval["macro_f1"], 4),
            "false_acceptance_oos_reduction": test_baseline_eval["abstention_metrics"]["false_acceptance_oos_count"] - test_selected_eval["abstention_metrics"]["false_acceptance_oos_count"]
        }
    }

    # 1. Save results/eval_intent_expanded.json
    out_json = RESULTS_DIR / "eval_intent_expanded.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved: {out_json}")

    # 2. Save results/eval_intent_expanded.csv
    out_csv = RESULTS_DIR / "eval_intent_expanded.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "split",
            "threshold",
            "accuracy",
            "macro_f1",
            "abstention_rate",
            "false_accept_oos_count",
            "false_accept_oos_rate",
            "false_reject_in_domain_count",
            "false_reject_in_domain_rate",
            "total_in_domain",
            "total_oos"
        ])
        for r in val_sweep_results:
            writer.writerow([
                "validation",
                r["threshold"],
                r["accuracy"],
                r["macro_f1"],
                r["abstention_rate"],
                round(r["false_acceptance_oos_rate"] * 20),
                r["false_acceptance_oos_rate"],
                round(r["false_rejection_in_domain_rate"] * 40),
                r["false_rejection_in_domain_rate"],
                40,
                20
            ])
        writer.writerow([
            "test_selected",
            test_selected_eval["threshold"],
            test_selected_eval["accuracy"],
            test_selected_eval["macro_f1"],
            test_selected_eval["abstention_metrics"]["abstention_rate"],
            test_selected_eval["abstention_metrics"]["false_acceptance_oos_count"],
            test_selected_eval["abstention_metrics"]["false_acceptance_oos_rate"],
            test_selected_eval["abstention_metrics"]["false_rejection_in_domain_count"],
            test_selected_eval["abstention_metrics"]["false_rejection_in_domain_rate"],
            40,
            20
        ])
        writer.writerow([
            "test_baseline",
            test_baseline_eval["threshold"],
            test_baseline_eval["accuracy"],
            test_baseline_eval["macro_f1"],
            test_baseline_eval["abstention_metrics"]["abstention_rate"],
            test_baseline_eval["abstention_metrics"]["false_acceptance_oos_count"],
            test_baseline_eval["abstention_metrics"]["false_acceptance_oos_rate"],
            test_baseline_eval["abstention_metrics"]["false_rejection_in_domain_count"],
            test_baseline_eval["abstention_metrics"]["false_rejection_in_domain_rate"],
            40,
            20
        ])
    print(f"Saved: {out_csv}")

    # 3. Create research/INTENT_BENCHMARK_CARD.md
    benchmark_card = f"""# EdgeNLP Intent Benchmark Card: Expanded 10-Category Evaluation

**Benchmark Identifier:** EXP-REQ-02  
**Evaluation Model:** `sentence-transformers/all-MiniLM-L6-v2` (22.71M parameters, 384-dimensional normalized embeddings)  
**Total Examples:** 120 distinct natural language queries  
**Partitioning:** 60 Validation (40 in-domain, 20 out-of-scope) / 60 Held-out Test (40 in-domain, 20 out-of-scope)  
**Candidate Intent Categories:** 10 diverse commercial and utility domains  

---

## 1. Candidate Categories & Domain Taxonomy

| Category ID | Plain-Language Name | Target Domain | Intent Semantics |
| :--- | :--- | :--- | :--- |
| `movie_ticket` | Book a movie ticket | Entertainment | Cinema ticket reservations, showtimes, theater seating. |
| `travel_info` | Ask for travel information | Travel / Transport | Flight schedules, train timetables, hotel availability, itineraries. |
| `security_concern` | Report a security concern | Cybersecurity / Banking | Suspicious logins, stolen credentials, lost device, card locking. |
| `refund_request` | Request a refund | E-Commerce | Billing disputes, defective merchandise returns, chargeback requests. |
| `store_hours` | Inquire about store hours | Retail Operations | Opening/closing hours, holiday schedules, branch addresses. |
| `technical_support` | Technical support | IT Support | Software crashes, OS errors, driver issues, wireless network failures. |
| `billing_inquiry` | Billing & invoice inquiry | Account Management | Fee explanations, statement downloads, autopay updates, invoice review. |
| `restaurant_reservation` | Restaurant reservation | Hospitality | Table bookings, party seating, menu inquiries, dietary allergen requests. |
| `package_tracking` | Track package delivery | Logistics | Shipping tracking numbers, delivery delays, misplaced packages. |
| `appointment_scheduling` | Schedule an appointment | Services / Medical | Doctor/dentist bookings, professional consultations, calendar reschedules. |

---

## 2. Threshold Selection & Evaluation Results

Strict experimental protocol was enforced: **The similarity threshold was tuned on the validation split ONLY**. The optimal threshold was selected by maximizing validation Macro-F1, and subsequently evaluated exactly once on the held-out test split.

### Validation Threshold Sweep (60 samples)
| Threshold ($\\tau$) | Accuracy | Macro-F1 | Abstention Rate | False Acceptance OOS | False Rejection In-Domain |
| :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for r in val_sweep_results:
        benchmark_card += f"| {r['threshold']:.2f} | {r['accuracy']*100:.1f}% | {r['macro_f1']:.4f} | {r['abstention_rate']*100:.1f}% | {r['false_acceptance_oos_rate']*100:.1f}% | {r['false_rejection_in_domain_rate']*100:.1f}% |\n"

    benchmark_card += f"""
### Frozen Held-Out Test Split Performance (60 samples)
* **Optimal Selected Threshold:** $\\tau = {best_thresh:.2f}$ (selected from validation sweep)
* **Test Accuracy @ Selected Threshold:** **{test_selected_eval['accuracy']*100:.2f}%**
* **Test Macro-F1 @ Selected Threshold:** **{test_selected_eval['macro_f1']:.4f}**
* **Baseline Comparison ($\\tau = 0.30$):** Accuracy = {test_baseline_eval['accuracy']*100:.2f}%, Macro-F1 = {test_baseline_eval['macro_f1']:.4f}
* **Abstention Precision:** {test_selected_eval['abstention_metrics']['abstention_precision']*100:.1f}%
* **Abstention Recall:** {test_selected_eval['abstention_metrics']['abstention_recall']*100:.1f}%
* **Out-of-Scope False Acceptance:** {test_selected_eval['abstention_metrics']['false_acceptance_oos_count']} / {test_selected_eval['abstention_metrics']['total_oos']} ({test_selected_eval['abstention_metrics']['false_acceptance_oos_rate']*100:.1f}%)
* **In-Domain False Rejection:** {test_selected_eval['abstention_metrics']['false_rejection_in_domain_count']} / {test_selected_eval['abstention_metrics']['total_in_domain']} ({test_selected_eval['abstention_metrics']['false_rejection_in_domain_rate']*100:.1f}%)

---

## 3. Methodological Limitations & Disclosure

1. **Curated Nature:** This benchmark is an expert-curated evaluation suite for edge semantic intent matching and threshold generalisation, not a massive public open-domain benchmark like CLINC-150.
2. **Fixed Candidates:** Candidate definitions use synthetic plain-language phrases. Performance will vary when deployed with domain-specific professional nomenclature without candidate tuning.
3. **Threshold Sensitivity:** The threshold $\\tau$ balances false acceptance of out-of-scope queries against false rejection of in-domain queries. Higher thresholds increase rejection safety at the cost of requiring closer query phrasing.
"""

    card_path = PROJECT_ROOT / "research" / "INTENT_BENCHMARK_CARD.md"
    with open(card_path, "w", encoding="utf-8") as f:
        f.write(benchmark_card)
    print(f"Saved: {card_path}")

    print("\n=== EXP-REQ-02 Execution Finished Successfully ===")
    return report


if __name__ == "__main__":
    run_expanded_intent_benchmark()
