import numpy as np

from src.fusion.attach_vision_evidence import apply_vision_uncertainty, sample_vision_probability


def test_apply_vision_uncertainty_degraded_scores_are_near_boundary_and_uncorrelated():
    probs = np.array([0.02, 0.98, 0.03, 0.97] * 50)  # strongly informative original scores
    output, is_degraded = apply_vision_uncertainty(probs, seed=1, degraded_fraction=1.0)
    assert is_degraded.all()  # fraction=1.0 -> everything degraded
    assert np.all((output >= 0.3) & (output <= 0.7))
    # degraded output must not just be a rescaled (rank-preserving) copy of the original --
    # otherwise a downstream model could undo it and vision would trivially stay perfect
    assert np.corrcoef(output, probs)[0, 1] < 0.3


def test_apply_vision_uncertainty_zero_fraction_leaves_unchanged():
    probs = np.array([0.05, 0.95, 0.1, 0.9])
    output, is_degraded = apply_vision_uncertainty(probs, seed=1, degraded_fraction=0.0)
    assert not is_degraded.any()
    np.testing.assert_array_equal(output, probs)


def test_apply_vision_uncertainty_roughly_matches_fraction():
    probs = np.random.default_rng(0).uniform(0, 1, 2000)
    _, is_degraded = apply_vision_uncertainty(probs, seed=2, degraded_fraction=0.35)
    frac = is_degraded.mean()
    assert 0.30 <= frac <= 0.40


def test_sample_vision_probability_only_from_matching_label():
    probs = np.array([0.1, 0.2, 0.8, 0.9, 0.05])
    labels = np.array([0, 0, 1, 1, 0])
    rng = np.random.default_rng(0)
    sampled = sample_vision_probability(probs, labels, target_label=1, n=10, rng=rng)
    assert set(sampled.tolist()) <= {0.8, 0.9}


def test_sample_vision_probability_correct_count():
    probs = np.array([0.1, 0.9])
    labels = np.array([0, 1])
    rng = np.random.default_rng(0)
    sampled = sample_vision_probability(probs, labels, target_label=0, n=7, rng=rng)
    assert len(sampled) == 7


def test_sample_vision_probability_raises_on_empty_pool():
    probs = np.array([0.1, 0.2])
    labels = np.array([0, 0])
    rng = np.random.default_rng(0)
    try:
        sample_vision_probability(probs, labels, target_label=1, n=3, rng=rng)
        assert False, "expected ValueError"
    except ValueError:
        pass
