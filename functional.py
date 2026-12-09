import numpy as np
from num_grad import Tensor

def softmax(logits : Tensor) -> Tensor:
    logits = logits - logits.data.max(axis=1, keepdims=True)
    e = logits.exp()
    probs = e / e.sum(axis=1, keepdims=True)
    return probs

def cross_entropy(probs : Tensor, targets : np.ndarray) -> Tensor:
    B, D = probs.shape
    one_hot = np.zeros(shape=(B, D))
    for i in range(B):
        one_hot[i, targets[i]] = 1.0
    p = probs.log() * one_hot
    tot_loss = p.sum()
    return -tot_loss / B

def mse_loss(pred : Tensor, targets : np.ndarray) -> Tensor:
    e_sq = (pred - targets)**2
    return e_sq.sum() / len(targets)


##################################################################

def im2col(image : np.ndarray, kernel_size : int) -> np.ndarray:
    '''
    image : np.ndarray (B, channels, H, W)
        -> B is the batch size
        -> channels = 1 for gray scale images
    '''
    B, _, H, W = image.shape
    out_h = H - kernel_size + 1
    out_w = W - kernel_size + 1
    out = np.zeros(shape=(B, out_h * out_w, kernel_size * kernel_size))
    for i in range(kernel_size):
        for j in range(kernel_size):
            block = image[:, 0, i : i + out_h, j : j + out_w]
            col = kernel_size * i + j
            out[:, :, col] = block.reshape(B, -1)

    return out.reshape(-1, kernel_size * kernel_size)
            
def max_pool2d(x : Tensor) -> Tensor:
    B, H, W, C = x.shape
    return x.reshape(B, H//2, 2, W//2, 2, C).max(axis=(2, 4))



