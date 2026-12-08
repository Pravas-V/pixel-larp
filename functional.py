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

##################################################################

def im2col(image : np.ndarray, kernel_size : int) -> np.ndarray:
    _, H, W = image.shape
    out_h = H - kernel_size + 1
    out_w = W - kernel_size + 1
    out = np.zeros(shape=(out_h * out_w, kernel_size * kernel_size))
    for y in range(out_h):
        for x in range(out_w):
            patch = image[:, y: y + kernel_size, x: x + kernel_size].reshape(-1)
            out[y * out_w + x] = patch

    return out
            



