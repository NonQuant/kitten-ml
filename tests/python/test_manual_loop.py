import numpy as np

import kittenlearn as kl
from kittenlearn import nn
from kittenlearn.datasets import make_blobs, make_xor
from kittenlearn.neural_network import NeuralNet
from kittenlearn.preprocessing import StandardScaler


class MLP(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_in, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_out),
        )

    def forward(self, x):
        return self.layers(x)


def test_a_hand_written_training_loop_learns():
    kl.manual_seed(0)
    ds = (
        make_blobs(300, centers=3, n_features=4, cluster_std=2.0, seed=2)
        .split(seed=2)
        .preprocess(StandardScaler())
    )
    model = MLP(ds.n_features, ds.n_outputs)
    opt = kl.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    accuracies = []

    for epoch in range(20):
        model.train()
        for xb, yb in ds.train.batches(32, seed=epoch):
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        with kl.no_grad():
            predicted = model(ds.val.X).numpy().argmax(axis=1)
        accuracies.append((predicted == ds.val.y_encoded).mean())

    assert accuracies[-1] > 0.8


def test_a_small_mlp_solves_xor():
    ds = make_xor(400, noise=0.1, seed=3).split(seed=3)
    net = NeuralNet(nn.mlp([8], "tanh"), lr=0.05).fit(ds, epochs=60, verbose=0)
    assert np.mean(net.predict(ds.test) == ds.test.y) >= 0.99
