import numpy as np
from num_grad import Tensor

class SGD:

    def __init__(self, params : list[Tensor], lr : float):
        self.params = params
        self.lr = lr

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = np.zeros_like(p.data)

    def step(self) -> None:
        for p in self.params:
            p.data -= self.lr * p.grad
    