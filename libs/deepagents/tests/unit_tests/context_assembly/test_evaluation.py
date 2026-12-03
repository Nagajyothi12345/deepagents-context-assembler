import runpy
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def evaluation(tmp_path_factory):
    script = Path(__file__).resolve().parents[3] / "scripts" / "context_assembly_demo.py"
    evaluate = runpy.run_path(str(script))["evaluate"]
    return evaluate(tmp_path_factory.mktemp("evaluation"))


def test_comparison_has_four_cases(evaluation):
    assert len(evaluation["cases"]) == 4
    assert sum(case["status"] == "admitted" for case in evaluation["cases"]) == 3
    assert evaluation["sdk_smoke"]["reports"] == 1


def test_admitted_fixtures_fit(evaluation):
    for case in evaluation["cases"]:
        if case["status"] == "admitted":
            assert case["assembled_request_units"] <= case["input_limit"]


def test_required_evidence_beats_naive_prefix(evaluation):
    for case in evaluation["cases"]:
        if case["status"] == "admitted":
            assert case["assembled_facts_retained"] == case["required_facts"]
            assert case["naive_prefix_facts_retained"] < case["required_facts"]


def test_overflow_fixture_explicitly_rejected(evaluation):
    case = next(case for case in evaluation["cases"] if case["name"] == "mandatory_overflow")
    assert case["status"] == "rejected"
    assert case["model_called"] is False
