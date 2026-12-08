import numpy as np
from num_grad import Tensor
from optim import SGD
from nn import MLP
from functional import softmax, cross_entropy
from datasets import load_mnist, get_batch


def evaluate(model: MLP, images: np.ndarray, labels: np.ndarray) -> float:
    logits = model(Tensor(images))
    pred = np.argmax(logits.data, axis=1)
    return np.mean(pred == labels)


def train(layer_sizes: list[int], train_images: np.ndarray, train_labels: np.ndarray,
          test_images: np.ndarray, test_labels: np.ndarray,
          steps: int = 300000, lr: float = 0.1, batch_size: int = 128) -> tuple[MLP, list[float]]:

    model = MLP(layer_sizes)
    opt = SGD(model.parameters(), lr=lr)

    losses = []
    for step in range(steps):
        if step == int(steps * 0.8):
            opt.lr = lr / 10

        xb, yb = get_batch(train_images, train_labels, batch_size=batch_size)
        logits = model(Tensor(xb))
        probs = softmax(logits)
        loss = cross_entropy(probs, yb)
        losses.append(loss.data)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step == 0 or (step + 1) % 2500 == 0:
            test_acc = evaluate(model, test_images, test_labels)
            print(f'step {step + 1}: train loss = {loss.data:.4f}, test acc = {test_acc:.4f}')

    return model, losses


if __name__ == "__main__":
    train_labels, train_images, test_labels, test_images = load_mnist()
    model, losses = train([784, 128, 10], train_images, train_labels, test_images, test_labels)