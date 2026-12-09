import numpy as np
import matplotlib.pyplot as plt
from num_grad import Tensor
from nn import MLP
from optim import AdamW
from functional import mse_loss
from visualize import draw_network, plot_regression


def f(x: np.ndarray) -> np.ndarray:
    return np.square(x)


x_min, x_max = -3, 3
x = np.linspace(x_min, x_max, 100).reshape(-1, 1)              # (100, 1)
targets = f(x) + np.random.normal(scale=0.02, size=x.shape)   # (100, 1)

model = MLP([1, 8, 1])
opt = AdamW(model.parameters(), lr=0.01)
steps = 5000
for step in range(steps):
    if step == int(0.8 * steps):
        opt.lr = opt.lr / 10
    loss = mse_loss(model(Tensor(x)), targets)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step == 0 or (step + 1) % 1000 == 0:
        print(f'step {step + 1}: loss = {loss.data:.5f}')

plot_regression(model, f, x_min, x_max)
draw_network(model, np.array([2.5]))
plt.show()