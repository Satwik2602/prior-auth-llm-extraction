"""Offline check of the deterministic Access Score. Run: python tests/test_scoring.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline import compute_access_score  # noqa: E402

MOST_OPEN = {
    "param_number_of_steps_through_brands": "0",
    "param_number_of_steps_through_generic": "0",
    "param_reauthorization_required": "No",
    "param_reauthorization_duration": "",
    "param_step_through_phototherapy": "No",
    "param_initial_authorization_duration": "12",
    "param_age": "No",
    "param_tb_test_required": "No",
    "param_quantity_limits": "No",
    "param_specialist_types": "",
}

MOST_RESTRICTIVE = {
    "param_number_of_steps_through_brands": "5",
    "param_number_of_steps_through_generic": "4",
    "param_reauthorization_required": "Yes",
    "param_reauthorization_duration": "3",
    "param_step_through_phototherapy": "Yes",
    "param_initial_authorization_duration": "3",
    "param_age": ">=18",
    "param_tb_test_required": "Yes",
    "param_quantity_limits": "2 pens per 28 days",
    "param_specialist_types": "Dermatologist; Rheumatologist",
    "_specialist_logic": "and",
}

if __name__ == "__main__":
    # 93 = all credits except reauth duration, which only scores when reauth is required
    assert compute_access_score(MOST_OPEN, return_raw=True) == 93
    assert compute_access_score(MOST_OPEN) == 100                         # bucketed to {0,25,50,75,100}
    assert compute_access_score(MOST_RESTRICTIVE, return_raw=True) == 2  # 1 + 1 step-count floor pts
    assert compute_access_score(MOST_RESTRICTIVE) == 0
    # "FDA labelled age" falls back to the brand's FDA minimum age (TREMFYA >=6 -> 2 pts, not 4)
    fda = {**MOST_OPEN, "param_age": "FDA labelled age"}
    assert compute_access_score(fda, brand="TREMFYA", return_raw=True) == 91
    # same input -> same score
    assert compute_access_score(MOST_OPEN) == compute_access_score(dict(MOST_OPEN))
    print("ok")
