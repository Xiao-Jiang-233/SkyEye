import pytest

from scripts.benchmark_cpu_holdout import (
    _format_duration,
    _target_frequency_estimate,
)


def test_target_frequency_estimate_scales_time_in_the_right_direction():
    assert _target_frequency_estimate(10.0, 4.5, 3.0) == pytest.approx(15.0)
    assert _target_frequency_estimate(10.0, 2.0, 3.0) == pytest.approx(20.0 / 3.0)


@pytest.mark.parametrize("measured_ghz", [None, 0.0, -1.0])
def test_target_frequency_estimate_rejects_invalid_frequency(measured_ghz):
    assert _target_frequency_estimate(10.0, measured_ghz, 3.0) is None


def test_format_duration():
    assert _format_duration(65.25) == "01m 05.2s"
    assert _format_duration(3661.0) == "1h 01m 01.0s"
