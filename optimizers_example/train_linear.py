# optimizers_example/train_linear.py
"""
Toy demo: simple linear regression using NumPy and the local optimizers.Adam
Run this after you pip install -e libs/optimizers
"""
import numpy as np
from optimizers import Adam

# synthetic data: y = 3x + 2 + noise
np.random.seed(0)
x = np.random.randn(100, 1)
true_w = np.array([[3.0]])
true_b = np.array([2.0])
y = x @ true_w + true_b + 0.1 * np.random.randn(100, 1)

# model params
w = np.random.randn(1, 1)
b = np.random.randn(1)

# simple MSE loss
def forward(x, w, b):
    return x @ w + b

def loss_and_grads(x, y, w, b):
    preds = forward(x, w, b)
    err = preds - y
    loss = float((err ** 2).mean())
    # gradients (mean squared error)
    gw = (2.0 / x.shape[0]) * (x.T @ err)
    gb = (2.0 / x.shape[0]) * err.sum(axis=0)
    return loss, [gw, gb]

opt = Adam(lr=0.1)
params = [w, b]

for epoch in range(200):
    loss, grads = loss_and_grads(x, y, w, b)
    opt.update(params, grads)
    if epoch % 20 == 0:
        print(f"epoch {epoch:03d} loss {loss:.6f} w {w.ravel()} b {b}")
