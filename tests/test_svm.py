import random

import pytest

from svmlite import accuracy, hinge_loss, margin_width, predict, train


def blobs(seed=0, per_class=40, spread=0.6):
    rng = random.Random(seed)
    rows, labels = [], []
    for _ in range(per_class):
        rows.append([rng.gauss(2, spread), rng.gauss(2, spread)])
        labels.append(1)
        rows.append([rng.gauss(-2, spread), rng.gauss(-2, spread)])
        labels.append(-1)
    return rows, labels


def test_separates_two_blobs():
    rows, labels = blobs()
    model = train(rows, labels, C=1.0)
    assert accuracy(model, rows, labels) == 1.0
    assert margin_width(model) > 0
    assert 0 < len(model["support_vectors"]) < len(rows)


def test_weights_are_finite_and_labels_are_clean():
    rows, labels = blobs(seed=3, spread=1.2)
    model = train(rows, labels, C=1.0)
    assert all(abs(weight) < 1e6 for weight in model["weights"])
    assert set(predict(model, rows)) <= {-1, 1}
    assert accuracy(model, rows, labels) > 0.8


def test_hinge_loss_is_low_on_separable_data():
    rows, labels = blobs()
    model = train(rows, labels, C=1.0)
    assert hinge_loss(model, rows, labels) < 0.2


def test_smaller_c_gives_a_wider_margin():
    # a small C allows more violations, which buys a wider margin; that is the property that holds here,
    # not "bigger C always fits the training set better" (the demo shows why)
    rows, labels = blobs(seed=5, spread=1.4)
    soft = train(rows, labels, C=0.01, max_iterations=60)
    hard = train(rows, labels, C=10.0, max_iterations=60)
    assert margin_width(soft) > margin_width(hard)
    assert len(soft["support_vectors"]) > len(hard["support_vectors"])


def test_deterministic_with_a_seed():
    rows, labels = blobs(seed=7)
    first = train(rows, labels, seed=3)
    second = train(rows, labels, seed=3)
    assert first["weights"] == second["weights"]
    assert first["bias"] == second["bias"]


def test_validation():
    rows, labels = blobs()
    with pytest.raises(ValueError):
        train([], [])
    with pytest.raises(ValueError):
        train([[1.0]], [1, -1])
    with pytest.raises(ValueError):
        train([[1.0], [1.0, 2.0]], [1, -1])
    with pytest.raises(ValueError):
        train([[1.0]], [0])
    with pytest.raises(ValueError):
        train(rows, labels, C=0)
    with pytest.raises(ValueError):
        predict({"weights": [1.0, 2.0], "bias": 0.0}, [[1.0]])
