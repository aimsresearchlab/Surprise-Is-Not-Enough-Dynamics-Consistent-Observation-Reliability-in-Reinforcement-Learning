import numpy as np
import pytest

from dcr.faults.families import ALL_FAMILIES, FaultProcess, FaultSampler, FaultSpec, corrupt_episode

T, D, ONSET = 120, 5, 30
SCALES = np.array([1.0, 0.5, 2.0, 1.5, 0.8])


@pytest.fixture
def clean():
    return np.cumsum(np.random.default_rng(0).normal(size=(T, D)), axis=0).astype(np.float32)


def spec(family, **kw):
    channels = (1, 3) if family == "swap" else (2,)
    return FaultSpec(family=family, channels=channels, onset=ONSET, **kw)


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_only_faulted_channels_change_and_only_after_onset(clean, family):
    s = spec(family)
    out, mask = corrupt_episode(clean, s, SCALES, np.random.default_rng(1))
    others = [d for d in range(D) if d not in s.channels]
    np.testing.assert_array_equal(out[:ONSET], clean[:ONSET])
    np.testing.assert_array_equal(out[:, others], clean[:, others])
    expected = np.zeros((T, D), bool)
    expected[ONSET:, list(s.channels)] = True
    np.testing.assert_array_equal(mask, expected)
    assert not np.array_equal(out[ONSET:], clean[ONSET:])


def test_freeze_is_constant(clean):
    out, _ = corrupt_episode(clean, spec("freeze"), SCALES, np.random.default_rng(0))
    assert np.all(out[ONSET:, 2] == clean[ONSET, 2])


def test_lag_is_shifted_clean(clean):
    out, _ = corrupt_episode(clean, spec("lag", params={"lag": 7}), SCALES, np.random.default_rng(0))
    np.testing.assert_array_equal(out[ONSET:, 2], clean[ONSET - 7:T - 7, 2])


def test_drift_is_linear(clean):
    out, _ = corrupt_episode(clean, spec("drift", params={"rate": 0.02}), SCALES, np.random.default_rng(0))
    np.testing.assert_allclose((out - clean)[ONSET:, 2], 0.02 * SCALES[2] * np.arange(1, T - ONSET + 1), atol=1e-4)


def test_swap_exchanges_channels(clean):
    out, _ = corrupt_episode(clean, spec("swap"), SCALES, np.random.default_rng(0))
    np.testing.assert_array_equal(out[ONSET:, [1, 3]], clean[ONSET:, [3, 1]])


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_finite_duration_recovers(clean, family):
    out, mask = corrupt_episode(clean, spec(family, duration=20), SCALES, np.random.default_rng(1))
    np.testing.assert_array_equal(out[ONSET + 20:], clean[ONSET + 20:])
    assert not mask[ONSET + 20:].any()


def test_swap_needs_two_channels():
    with pytest.raises(ValueError):
        FaultProcess(FaultSpec("swap", (1,), 5), D, SCALES, np.random.default_rng(0))


def test_sampler_is_persistent_by_default():
    s = FaultSampler(ALL_FAMILIES, D, np.random.default_rng(0))
    assert all(s.sample().duration is None for _ in range(50))


def test_intermittent_fault_recurs_and_refreezes(clean):
    s = spec("freeze", duration=10, period=25)
    out, mask = corrupt_episode(clean, s, SCALES, np.random.default_rng(0))
    active = np.array([t >= ONSET and (t - ONSET) % 25 < 10 for t in range(T)])
    np.testing.assert_array_equal(mask[:, 2], active)
    np.testing.assert_array_equal(out[~active], clean[~active])
    second = ONSET + 25
    assert np.all(out[second:second + 10, 2] == clean[second, 2])
