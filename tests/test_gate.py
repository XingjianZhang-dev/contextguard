"""Proposition 2 and the behaviour of the calibration gate on channels with known structure."""

import numpy as np

from contextguard import ContextGuard, fit_statistics
from contextguard.statistics import conditional_predictor, training_segments


def test_gated_reconstruction_never_loses_to_the_fallback_on_calibration(sensors):
    """With the clipped weight, the calibration error is at most the pooled-mean error (I_j >= 0)."""
    x, split = sensors
    s = fit_statistics(x[:split])
    _, cal = training_segments(x[:split])
    cal = np.concatenate(cal)
    predict = conditional_predictor(s.pooled_mean.astype(float), s.covariance.astype(float))
    for j in range(s.channels):
        others = np.arange(s.channels) != j
        y = cal[:, j] - s.pooled_mean[j]
        p = predict(j, cal[:, others], others) - s.pooled_mean[j]
        assert np.sum((y - s.weight[j] * p) ** 2) <= np.sum(y**2) + 1e-9
        assert s.improvement[j] >= 0


def test_gate_activates_peers_and_abstains_on_independent_channel(sensors):
    x, split = sensors
    s = fit_statistics(x[:split])
    assert s.gate[0] > 0.9 and s.gate[1] > 0.9
    assert s.gate[2] == 0  # independent channel: no recovery
    assert s.improvement[2] < 0.05


def test_recovery_of_a_failed_peer_beats_temporal_repair(sensors):
    x, split = sensors
    guard = ContextGuard().fit(x[:split])
    errors = {"contextguard": [], "topology": []}
    for start in range(split + 200, len(x) - 512, 97):
        ctx = x[start : start + 512].copy()
        truth = ctx[:, 0].copy()
        ctx[:, 0] = np.nan
        for method in errors:
            errors[method].append(np.mean((guard.repair(ctx, method=method)[:, 0] - truth) ** 2))
    assert np.mean(errors["contextguard"]) < 0.1 * np.mean(errors["topology"])


def test_deployed_improvement_satisfies_the_identity_of_proposition_3(sensors):
    """D_j ||x||^2 = (||y||^2 - ||y - g p||^2) + n g mu [(2 - g) mu + 2 ybar + 2 (1 - g) pbar]."""
    x, split = sensors
    train = x[:split] + np.array([0.0, 3.0, -2.0, 1.0]) * np.linspace(0, 1, split)[:, None]  # drifting levels
    s = fit_statistics(train)
    _, cal = training_segments(train)
    cal = np.concatenate(cal)
    mu = s.pooled_mean.astype(float)
    predict = conditional_predictor(mu, s.covariance.astype(float))
    assert np.abs(mu).max() > 0.05  # the two baselines differ
    for j in range(s.channels):
        others = np.arange(s.channels) != j
        g, n = float(s.gate[j]), cal.shape[0]
        y = cal[:, j] - mu[j]
        p = predict(j, cal[:, others], others) - mu[j]
        centred = np.sum(y**2) - np.sum((y - g * p) ** 2)
        shift = n * g * mu[j] * ((2 - g) * mu[j] + 2 * y.mean() + 2 * (1 - g) * p.mean())
        total = np.sum(cal[:, j] ** 2)
        assert abs(s.deployed_improvement[j] * total - (centred + shift)) <= 1e-6 * total
        if g == 0:
            assert s.deployed_improvement[j] == 0


def test_smallest_eigenvalue_is_reported_and_an_indefinite_pairwise_matrix_warns(sensors):
    import warnings

    x, split = sensors
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fit_statistics(x[:split]).min_eigenvalue > 0
    # three channels observed pair by pair with mutually inconsistent correlations (+, +, -)
    rng = np.random.default_rng(3)
    z = rng.normal(size=(3000, 1))
    noise = lambda: 0.05 * rng.normal(size=(1000,))  # noqa: E731
    data = np.full((3000, 3), np.nan)
    data[:1000, 0], data[:1000, 1] = z[:1000, 0] + noise(), z[:1000, 0] + noise()
    data[1000:2000, 1], data[1000:2000, 2] = z[1000:2000, 0] + noise(), z[1000:2000, 0] + noise()
    data[2000:, 0], data[2000:, 2] = z[2000:, 0] + noise(), -z[2000:, 0] + noise()
    with np.errstate(all="ignore"), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s = fit_statistics(data[rng.permutation(3000)])
    assert s.min_eigenvalue < -0.5
    assert any("positive semidefinite" in str(w.message) for w in caught)
