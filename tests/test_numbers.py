"""
Role: Tests for the generator of numbers and claims quoted in the manuscript.
Description: The generator is what keeps the prose true after a rerun, so these
tests pin its two protections: the grammar and stated reason of generated
clauses, and the refusal to write numbers when a qualitative claim in the text
no longer holds.
Author: Dennies Bor
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPOSITORY = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "write_numbers", REPOSITORY / "scripts" / "write_numbers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


numbers = _load()


def _consistent_values() -> dict[str, str]:
    return {
        "nSites": "1616", "nLowAsymmetry": "400", "nFitTarget": "1200",
        "syntheticPeakMedian": "20", "stormPeakMedian": "20", "lateStormPeakMedian": "20",
        "syntheticMagnitudeMedian": "28", "stormMagnitudeMedian": "30",
        "syntheticVectorMedian": "43", "stormVectorMedian": "46", "lateStormVectorMedian": "47",
        "syntheticReductionMedian": "42", "stormReductionMedian": "46",
        "syntheticMisfitMedian": "2.2", "stormMisfitMedian": "1.9",
        "syntheticProcessingMedian": "1.2", "stormProcessingMedian": "1.0",
        "withheldCode": "BRW", "withheldPeak": "4954", "withheldPredictedPeak": "2221",
        "farCode": "HON", "farVector": "43", "closeVectorWorst": "51",
        "sourceVectorMedian": "48", "sourceBandVectorMedian": "80", "isolationRatio": "1.2",
        "budgetMagneticMedian": "93", "budgetGroundMedian": "46", "budgetChainMedian": "96",
        "budgetMagneticPeakMedian": "35", "budgetGroundPeakMedian": "20",
        "budgetExceedPercent": "96",
        "covVarianceMismatch": "1e-06", "covCrossMedian": "5", "covKrigingFloor": "98",
        "covGroundRhoFloor": "90",
        "sensReferenceScalar": "57.3", "sensNearestScalar": "63.5", "sensMeanScalar": "59.2",
        "sensMeanHundred": "7", "sensReferenceHundred": "11", "sensNearestHundred": "22",
        "sensCoverageLow": "65.1", "sensCoverageHigh": "91.2",
        "sensErrorLow": "53.9", "sensErrorHigh": "58.1",
        "extremeSites": "11", "extremeBandSites": "10", "priorRatioHigh": "0.21",
        "extremeOtherLocalMax": "1.09", "extremeMeasurementMax": "4.0",
        "nVectorBelowMagnitude": "0", "covCrossMax": "100",
    }


def test_refusal_clause_agrees_in_number_and_states_the_reason():
    one = numbers.refusal_clause([dict(site="REK58", shortest_retained_s=11.6,
                                       longest_retained_s=528.52)], 150.0)
    assert one.startswith("one site, REK58, is excluded because its longest retained period")
    assert r"\SI{529}{\second}" in one and r"\SI{600}{\second}" in one
    two = numbers.refusal_clause([dict(site="CAY08", shortest_retained_s=19.7,
                                       longest_retained_s=273.1),
                                  dict(site="REK58", shortest_retained_s=11.6,
                                       longest_retained_s=528.52)], 150.0)
    assert two.startswith("two sites, CAY08 and REK58, are excluded because their")
    three = numbers.refusal_clause([dict(site=name, shortest_retained_s=10.0,
                                         longest_retained_s=500.0) for name in "ABC"], 150.0)
    assert "A, B, and C" in three
    assert numbers.refusal_clause([], 150.0) == "every site meets this requirement"


def test_refusal_clause_refuses_a_reason_the_periods_do_not_support():
    with pytest.raises(ValueError):
        numbers.refusal_clause([dict(site="LONG1", shortest_retained_s=11.6,
                                     longest_retained_s=900.0)], 150.0)


def test_consistent_results_support_every_claim():
    assert numbers.check_claims(_consistent_values(), floor_storm_percent=0.24) == []


def test_a_magnetic_term_below_the_ground_term_is_caught():
    values = _consistent_values()
    values["budgetMagneticMedian"] = "40"
    failed = numbers.check_claims(values, floor_storm_percent=0.24)
    assert any("exceeds the ground term" in claim for claim in failed)


def test_drives_that_disagree_are_caught():
    values = _consistent_values()
    values["stormPeakMedian"] = "35"
    values["lateStormPeakMedian"] = "35"
    failed = numbers.check_claims(values, floor_storm_percent=0.24)
    assert any("drives give similar" in claim for claim in failed)


def test_an_error_near_the_control_discrepancy_is_caught():
    failed = numbers.check_claims(_consistent_values(), floor_storm_percent=5.0)
    assert any("control processing discrepancy" in claim for claim in failed)


def test_a_reduction_term_that_no_longer_dominates_is_caught():
    values = _consistent_values()
    values["stormMisfitMedian"] = "20"
    failed = numbers.check_claims(values, floor_storm_percent=0.24)
    assert any("order of magnitude smaller" in claim for claim in failed)


def test_a_kriging_error_above_a_baseline_is_caught():
    values = _consistent_values()
    values["sensReferenceScalar"] = "60.0"
    failed = numbers.check_claims(values, floor_storm_percent=0.24)
    assert any("both baselines" in claim for claim in failed)


def test_a_predicted_peak_that_is_not_below_the_recorded_peak_is_caught():
    values = _consistent_values()
    values["withheldPredictedPeak"] = values["withheldPeak"]
    failed = numbers.check_claims(values, floor_storm_percent=0.24)
    assert any("falls short of the recorded peak" in claim for claim in failed)


def _study_row(asymmetry: float, error: float, storm: bool, late: bool) -> dict[str, str]:
    keys = ("peak_relative_error", "waveform_relative_error", "vector_relative_error",
            "reduction_vector_error", "misfit_vector_error", "processing_vector_error",
            "processing_peak_error")
    row = dict(asymmetry=str(asymmetry), fit_rms="0.9", n_bands="20")
    for prefix, kept in (("", True), ("storm_", storm), ("storm300_", late)):
        row.update({prefix + key: str(error if kept else float("nan")) for key in keys})
    return row


def test_storm_summaries_keep_the_full_population_and_count_each_drive():
    emtf = [_study_row(0.1, 0.1, True, True), _study_row(0.4, 0.3, True, False),
            _study_row(0.7, 0.5, False, False)]
    values = numbers.ground_macros(emtf)
    assert values["nSites"] == "3"
    assert values["nStormSites"] == "2"
    assert values["nLateStormSites"] == "1"
    assert values["syntheticVectorMedian"] == "30"
    assert values["stormVectorMedian"] == "20"
    assert values["lateStormVectorMedian"] == "10"
    assert values["nFitTarget"] == "3"


def test_source_summaries_use_the_distances_of_eligible_sites():
    source = [dict(code="A", relative_peak_error=".2", relative_rms=".5",
                   nearest_neighbour_km="400", observed_peak_nt="500", predicted_peak_nt="450"),
              dict(code="B", relative_peak_error=".3", relative_rms=".6",
                   nearest_neighbour_km="800", observed_peak_nt="600", predicted_peak_nt="520")]
    budget = dict(magnetic_field_vector_error_150s_band=dict(A=0.7, B=0.9))
    values = numbers.source_macros(source, np.array([100.0, 200.0]), budget)
    assert values["siteKm"] == "150"
    assert values["observatoryKm"] == "600"
    assert values["sourceBandVectorMedian"] == "80"
    assert values["withheldCode"] == "B"
