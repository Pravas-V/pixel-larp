from num_grad import Tensor

class Linear:

    def __init__(self, in_features : int, out_features : int):
        self.weight = Tensor.randn(shape=(in_features, out_features), std=(2 / in_features) ** 0.5)
        self.bias = Tensor.zeros(shape=(out_features, ))

    def __call__(self, x : Tensor) -> Tensor:
        return x @ self.weight + self.bias

    def parameters(self) -> list[Tensor]:
        return [self.weight, self.bias]

