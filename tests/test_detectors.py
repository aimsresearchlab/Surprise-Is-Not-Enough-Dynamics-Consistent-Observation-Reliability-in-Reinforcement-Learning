import numpy as np
import pytest

from dcr.detectors.base import rolling_sums
from dcr.detectors.baselines import (DEXTER, InnovationGate, ProbabilisticEnsemble, ReconstructionError, TemporalJump,
                                     TwoSidedInnovation, _stack_windows)
from dcr.detectors.dcr import ALL_FEATURES, DCRDetector, FeatureExtractor
from dcr.detectors.predictor import DynamicsPredictor, make_windows
from dcr.detectors.twosided import TwoSidedStat
from dcr.faults.families import ALL_FAMILIES, FaultSampler

D, A, CUT = 4, 2, 60


def episode(rng, T=100):
    act = rng.normal(size=(T, A)).astype(np.float32)
    obs = np.zeros((T, D), np.float32)
    M = 0.9 * np.eye(D) + 0.05
    B = np.random.default_rng(7).normal(size=(A, D)) * 0.3
    for t in range(1, T):
        obs[t] = obs[t - 1] @ M * 0.9 + act[t] @ B + rng.normal(size=D) * 0.05
    return obs, act


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    eps = [episode(rng) for _ in range(8)]
    X, Y = _stack_windows(eps, 1)
    full = DynamicsPredictor(D, A, epochs=3).fit(X, Y)
    masked = DynamicsPredictor(D, A, epochs=3, mask_channels=True).fit(X, Y)
    dets = [TemporalJump().fit(eps), ReconstructionError(epochs=2).fit(eps), DEXTER(n_estimators=10).fit(eps),
            TwoSidedInnovation(full).fit(eps), ProbabilisticEnsemble(D, A, K=2, epochs=2).fit(eps)]
    dets += [InnovationGate(full, n).fit(eps) for n in ("residual", "static", "obs")]
    dets += [TwoSidedStat(full, masked, mode=m, source=s) for m in ("perstep", "window", "multiscale") for s in ("full", "masked", "both")]
    dets += [TwoSidedStat(full, masked, mode="multiscale", sides="one", name="onesided_multiscale")]
    ext = FeatureExtractor(full, masked).fit_scales(eps)
    scales = np.concatenate([o for o, _ in eps]).std(0)
    dets.append(DCRDetector(ext, epochs=1).fit(eps, sampler=FaultSampler(ALL_FAMILIES, D, rng), scales=scales, rng=rng))
    return eps, full, masked, ext, dets


def test_detectors_are_causal(fitted):
    eps, _, _, _, dets = fitted
    obs, act = eps[0]
    obs2, act2 = obs.copy(), act.copy()
    obs2[CUT:] += 3.0
    act2[CUT:] -= 2.0
    for det in dets:
        s1, c1 = det.score(obs, act)
        s2, c2 = det.score(obs2, act2)
        np.testing.assert_allclose(s1[:CUT], s2[:CUT], atol=1e-4, err_msg=det.name)
        assert not np.allclose(s1[CUT:], s2[CUT:]), f"{det.name} ignores its input"
        if c1 is not None:
            np.testing.assert_allclose(c1[:CUT], c2[:CUT], atol=1e-4, err_msg=det.name)


def test_masked_prediction_ignores_its_own_channel(fitted):
    eps, _, masked, _, _ = fitted
    X, _, _ = make_windows(*eps[0], masked.k)
    base, _ = masked.predict_masked(X)
    for d in range(D):
        X2 = X.copy()
        X2[:, d] += 5.0
        pert, _ = masked.predict_masked(X2)
        np.testing.assert_allclose(pert[:, d], base[:, d], atol=1e-5)
        others = [j for j in range(D) if j != d]
        assert not np.allclose(pert[:, others], base[:, others])


def test_frozen_channel_gives_finite_features(fitted):
    eps, _, _, ext, _ = fitted
    obs, act = eps[0][0].copy(), eps[0][1]
    obs[30:, 1] = obs[30, 1]
    F = ext(obs, act)
    assert np.isfinite(F).all()
    assert F[-1, 1, ALL_FEATURES.index("log_win_var_diff")] < -5


def test_rolling_sums_match_direct_computation():
    x = np.random.default_rng(0).normal(size=(50, 3))
    S, S2, n = rolling_sums(x, 8)
    for t in (0, 3, 7, 8, 49):
        w = x[max(0, t - 7):t + 1]
        np.testing.assert_allclose(S[t], w.sum(0))
        np.testing.assert_allclose(S2[t], (w ** 2).sum(0))
        assert n[t, 0] == len(w)


def test_two_sided_flags_too_small_residuals_and_one_sided_does_not():
    z = np.zeros((200, 1), np.float32)
    two = TwoSidedStat(None, mode="multiscale")._stat(z, 0)
    one = TwoSidedStat(None, mode="multiscale", sides="one")._stat(z, 0)
    assert two[-1, 0] == pytest.approx(8.0)
    assert one[-1, 0] == 0.0
