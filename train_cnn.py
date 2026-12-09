import numpy as np
from num_grad import Tensor
from optim import AdamW
from nn import CNN
from functional import softmax, cross_entropy
from datasets import load_mnist, get_batch


def evaluate(model: CNN, images: np.ndarray, labels: np.ndarray, image_size: int, chunk_size: int = 1000) -> float:
    correct = 0
    for start in range(0, len(images), chunk_size):
        # slice this chunk of images and labels
        xb = images[start : start + chunk_size]
        yb = labels[start : start + chunk_size]
        # (n, 784) -> (n, 1, image_size, image_size); -1 lets numpy fill in n
        xb = xb.reshape(-1, 1, image_size, image_size)
        # run the model on a Tensor of xb -> logits (n, 10)
        logits = model(Tensor(xb))
        # add how many argmax predictions match yb
        correct += np.sum(np.argmax(logits.data, axis=1) == yb)
    return correct / len(images)    # fraction correct over all images


def train(model: CNN, train_images: np.ndarray, train_labels: np.ndarray,
          test_images: np.ndarray, test_labels: np.ndarray, image_size: int = 28,
          steps: int = 20000, lr: float = 1e-3, batch_size: int = 128) -> list[float]:

    opt = AdamW(model.parameters(), lr=lr)    # AdamW over the model's parameters

    losses = []
    for step in range(steps):
        # drop lr by 10x at 80% of steps (same as train.py)
        if step == int(0.8 * steps):
            opt.lr = opt.lr / 10

        xb, yb = get_batch(train_images, train_labels, batch_size=batch_size)
        # reshape xb to (B, 1, image_size, image_size)
        xb = xb.reshape(batch_size, 1, image_size, image_size)
        # forward: model -> softmax -> cross_entropy (same as train.py)
        logits = model(Tensor(xb))
        probs = softmax(logits)
        loss = cross_entropy(probs, yb)
        losses.append(loss.data)

        # zero grads, backward, step (same as train.py)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step == 0 or (step + 1) % 1000 == 0:
            test_acc = evaluate(model, test_images, test_labels, image_size)
            print(f'step {step + 1}: train loss = {loss.data:.4f}, test acc = {test_acc:.4f}')

    return losses


if __name__ == "__main__":
    train_labels, train_images, test_labels, test_images = load_mnist()
    model = CNN(image_size=28, out_channels=16, kernel_size=3, mlp_sizes=[128, 10])   # CNN(image_size, out_channels, kernel_size, mlp_sizes)
    losses = train(model, train_images, train_labels, test_images, test_labels)  # train(...) with image_size=28