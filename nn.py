from num_grad import Tensor
from functional import im2col, max_pool2d

class Linear:

    def __init__(self, in_features : int, out_features : int):
        self.weight = Tensor.randn(shape=(in_features, out_features), std=(2 / in_features) ** 0.5)
        self.bias = Tensor.zeros(shape=(out_features, ))

    def __call__(self, x : Tensor) -> Tensor:
        return x @ self.weight + self.bias

    def parameters(self) -> list[Tensor]:
        return [self.weight, self.bias]


class MLP: 

    def __init__(self, layer_sizes : list[int]):
        self.layer_sizes = layer_sizes
        self.layers = [Linear(layer_sizes[i], layer_sizes[i + 1]) for i in range(len(layer_sizes) - 1)]

    def __call__(self, x : Tensor) -> Tensor:
        for layer in self.layers[:-1]:
            x = layer(x).relu()
        x = self.layers[-1](x)
        return x

    def parameters(self) -> list[Tensor]:
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params


class Conv2d:

    def __init__(self, out_channels : int, kernel_size : int):
        self.weight = Tensor.randn(shape=(kernel_size * kernel_size, out_channels), std=(2 / (kernel_size * kernel_size))**0.5)
        self.bias = Tensor.zeros(shape=(out_channels, ))
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        

    def __call__(self, x : Tensor) -> Tensor:
        B, _, H, W = x.shape  # _ is the number of channels, it is always 1 for gray scale images
        table = Tensor(im2col(x.data, self.kernel_size))
        out = table @ self.weight + self.bias
        out_h = H - self.kernel_size + 1
        out_w = W - self.kernel_size + 1
        return out.reshape(B, out_h, out_w, self.out_channels)

    def parameters(self) -> list[Tensor]:
        return [self.weight, self.bias]


class CNN:

    def __init__(self, image_size : int, out_channels : int, kernel_size : int, mlp_sizes : list[int]):
        # make the conv layer, using out_channels and kernel_size
        self.conv = Conv2d(out_channels, kernel_size)
        # size of one image after conv, then after pool, then times channels
        # e.g. 28 -> 26 -> 13 -> 8*13*13 = 1352
        flattened = ((image_size - kernel_size + 1)//2)**2 * (out_channels)
        # your MLP; its first size is `flattened`, then the sizes the user gave
        # (join two lists with +, no extra brackets)
        self.mlp = MLP([flattened] + mlp_sizes)

    def __call__(self, x : Tensor) -> Tensor:
        # x: (B, 1, 28, 28). Grab B from x's shape (you need it to flatten)
        B = x.shape[0]
        # run the conv layer on x                   -> (B, 26, 26, 8)
        x = self.conv(x)
        # relu (a Tensor method you have)           -> same shape
        x = x.relu()
        # max_pool2d from functional                -> (B, 13, 13, 8)
        x = max_pool2d(x)
        # flatten: keep B, squash the rest; -1 lets numpy work out 1352
        x = x.reshape(B, -1)
        # run the mlp                               -> (B, 10) logits
        return self.mlp(x)

    def parameters(self) -> list[Tensor]:
        # both layers have .parameters() returning lists; join them into one list
        return self.conv.parameters() + self.mlp.parameters()
        

