"""
Role: Verify timestamp alignment and gap handling for observatory records.
Description: Synthetic IAGA reader outputs isolate missing rows, invalid times,
and the regular UTC grid used for magnetic interpolation.
Author: Dennies Bor
"""

import numpy as np
import pandas as pd
import pytest

from mt_tl.observatory import ObservatoryStack, load_storm


@pytest.fixture
def records(tmp_path, monkeypatch):
    import bezpy.mag

    frames = {}
    times = pd.date_range('2024-05-10', periods=1440, freq='min')
    values = np.arange(1440, dtype=float)
    for code in ('AAA', 'BBB'):
        directory = tmp_path / '2024' / code
        directory.mkdir(parents=True)
        path = directory / f'{code}20240510.min'
        path.touch()
        frames[code] = pd.DataFrame({'X': values, 'Y': values * 2, 'Z': -values}, index=times)

    def read(path, **kwargs):
        code = path.split('/')[-2]
        return frames[code].copy(), {'iaga code': code, 'geodetic latitude': '45', 'geodetic longitude': '260'}

    monkeypatch.setattr(bezpy.mag, 'read_iaga', read)
    return tmp_path, frames, times


def test_missing_row_is_counted_and_bridged_at_its_recorded_time(records):
    root, frames, times = records
    frames['BBB'] = frames['BBB'].drop(times[1])
    stack = load_storm(2024, ['20240510'], root=root)
    np.testing.assert_array_equal(stack.times, times.to_numpy())
    np.testing.assert_array_equal(stack.field[:, 0], stack.field[:, 1])
    assert stack.gap_fraction[1] == pytest.approx(1 / 1440)
    assert stack.sample_interval_s == 60


def test_long_missing_run_rejects_station_without_trimming_others(records):
    root, frames, times = records
    frames['BBB'] = frames['BBB'].drop(times[20:26])
    stack = load_storm(2024, ['20240510'], root=root)
    assert stack.codes == ['AAA']
    np.testing.assert_array_equal(stack.times, times.to_numpy())
    assert stack.field.shape == (1440, 1, 3)


def test_missing_endpoint_is_not_extrapolated(records):
    root, frames, times = records
    frames['BBB'] = frames['BBB'].drop(times[0])
    assert load_storm(2024, ['20240510'], root=root).codes == ['AAA']


@pytest.mark.parametrize('kind, message', [
    ('duplicate', 'duplicate IAGA timestamps'),
    ('off_grid', 'minute grid'),
    ('wrong_day', 'outside the requested day'),
    ('missing_time', 'invalid IAGA timestamps'),
])
def test_invalid_recorded_timestamps_are_rejected(records, kind, message):
    root, frames, times = records
    index = times.to_numpy().copy()
    index[1] = {'duplicate': index[0], 'off_grid': index[1] + np.timedelta64(30, 's'),
                'wrong_day': index[1] - np.timedelta64(1, 'D'), 'missing_time': np.datetime64('NaT')}[kind]
    frames['BBB'].index = pd.DatetimeIndex(index)
    with pytest.raises(ValueError, match=message):
        load_storm(2024, ['20240510'], root=root)


@pytest.mark.parametrize('days', [[], ['20240511', '20240510'], ['20240510', '20240512'], ['20230510']])
def test_invalid_day_sequence_is_rejected(records, days):
    with pytest.raises(ValueError, match='days'):
        load_storm(2024, days, root=records[0])


def test_irregular_stack_cannot_supply_an_fft_sampling_interval():
    times = pd.to_datetime(['2024-05-10T00:00', '2024-05-10T00:01', '2024-05-10T00:03']).to_numpy()
    stack = ObservatoryStack(['AAA'], np.zeros((1, 2)), times, np.zeros((3, 1, 3)), np.zeros(1))
    with pytest.raises(ValueError, match='regular and strictly increasing'):
        _ = stack.sample_interval_s
