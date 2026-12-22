"""A linear NeuralNet and LogisticRegression are the same model."""

import numpy as np
import pytest

from kittenlearn import nn
from kittenlearn.datasets import make_blobs
from kittenlearn.linear_model import LogisticRegression
from kittenlearn.neural_network import NeuralNet
from kittenlearn.preprocessing import StandardScaler


@pytest.mark.parametrize("centers", [2, 3])
def test_a_linear_net_agrees_with_logistic_regression(centers):
    ds = (
        make_blobs(400, centers=centers, n_features=4, cluster_std=3.0, seed=1)
        .split(seed=1)
        .preprocess(StandardScaler())
    )
    # weight_decay also penalises the bias, so the penalty is kept small.
    C = 1.0
    logistic = LogisticRegression(C=C, learning_rate=1.0, max_iter=5000).fit(ds)
    # The same penalty on two softmax outputs: LogisticRegression doubles it.
    penalty = (2 if centers == 2 else 1) / (C * len(ds.train))
    net = NeuralNet(
        nn.Linear(4, centers, seed=0), optimizer="sgd", lr=0.5, weight_decay=penalty
    ).fit(ds, epochs=500, batch_size=len(ds.train), verbose=0)
    agreed = [
        net.predict(split) == logistic.predict(split)
        for split in (ds.train, ds.val, ds.test)
    ]
    assert np.mean(np.concatenate(agreed)) >= 0.98
