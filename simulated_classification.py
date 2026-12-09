# THIS CODE WAS GENERATED USING CLAUDE

import numpy as np
import matplotlib.pyplot as plt
from num_grad import Tensor
from nn import MLP
from optim import AdamW
from functional import softmax, cross_entropy
from visualize import live_network, plot_classification

# 2 numbers in, 2 classes out: class 1 if x1 * x2 > 0 (same sign), else class 0
lo, hi = -2, 2
X = np.random.uniform(lo, hi, size=(400, 2))     # (400, 2)
y = (X[:, 0] * X[:, 1] > 0).astype(int)         # (400,)

model = MLP([2, 8, 2])
opt = AdamW(model.parameters(), lr=0.01)
steps = 3000
for step in range(steps):
    if step == int(0.8 * steps):
        opt.lr = opt.lr / 10
    logits = model(Tensor(X))
    loss = cross_entropy(softmax(logits), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step == 0 or (step + 1) % 500 == 0:
        acc = np.mean(np.argmax(logits.data, axis=1) == y)
        print(f'step {step + 1}: loss = {loss.data:.4f}, acc = {acc:.3f}')

plot_classification(model, X, y, lo, hi)
live_network(model, lo, hi, X, y)
plt.show()