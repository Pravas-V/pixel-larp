# THIS CODE WAS GENERATED USING CLAUDE

import numpy as np
import matplotlib.pyplot as plt
from nn import MLP


def forward_activations(model: MLP, x: np.ndarray) -> list[np.ndarray]:
    # same as MLP.__call__ but plain numpy, keeping every layer's output
    # x: (N, in_features) -> [input, hidden 1, ..., output], each (N, size)
    acts = [x]
    for i, layer in enumerate(model.layers):
        x = x @ layer.weight.data + layer.bias.data
        if i < len(model.layers) - 1:
            x = np.maximum(x, 0)
        acts.append(x)
    return acts


def draw_network(model: MLP, x: np.ndarray):
    # one example x: (in_features,)
    # node brightness = how hard it fires, line = activation * weight
    # blue pushes up, red pushes down, thicker = bigger push
    acts = [a[0] for a in forward_activations(model, x.reshape(1, -1))]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_facecolor('black'); ax.set_xticks([]); ax.set_yticks([])
    pos = [np.linspace(1, 0, len(a)) if len(a) > 1 else np.array([0.5]) for a in acts]

    for l, layer in enumerate(model.layers):
        push = acts[l][:, None] * layer.weight.data
        for i in range(push.shape[0]):
            for j in range(push.shape[1]):
                s = abs(push[i, j]) / (np.abs(push).max() + 1e-12)
                ax.plot([l, l + 1], [pos[l][i], pos[l + 1][j]], lw=3 * s, alpha=s,
                        color='tab:blue' if push[i, j] > 0 else 'tab:red')

    for l, a in enumerate(acts):
        bright = np.clip(np.abs(a) / (np.abs(a).max() + 1e-12), 0, 1)
        ax.scatter([l] * len(a), pos[l], s=400, c=np.stack([bright] * 3, axis=1), edgecolors='white', zorder=2)
    for i, v in enumerate(acts[-1]):
        ax.text(len(acts) - 1 + 0.1, pos[-1][i], f'{v:.2f}', color='white', va='center')
    return fig


def plot_regression(model: MLP, f, x_min: float, x_max: float):
    # top: true curve vs network (grey = range it trained on)
    # bottom: each hidden neuron's output as x sweeps -> one relu "bend" each
    xs = np.linspace(x_min - 2, x_max + 2, 400).reshape(-1, 1)
    acts = forward_activations(model, xs)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    top.axvspan(x_min, x_max, color='0.9')
    top.plot(xs, f(xs), 'k--', label='true')
    top.plot(xs, acts[-1], lw=2, label='network')
    top.legend()
    bottom.plot(xs, acts[1])
    bottom.set_title('hidden layer 1: each line is one neuron')
    return fig


def plot_classification(model: MLP, X: np.ndarray, y: np.ndarray, lo: float, hi: float):
    # left: class the network picks everywhere, with the data on top
    # right: where each hidden neuron (layer 1) fires
    g = np.linspace(lo, hi, 150)
    g1, g2 = np.meshgrid(g, g)
    pts = np.stack([g1.ravel(), g2.ravel()], axis=1)       # (150*150, 2)
    acts = forward_activations(model, pts)
    pred = np.argmax(acts[-1], axis=1).reshape(g1.shape)
    hidden = acts[1]                                       # (150*150, n_hidden)

    n = hidden.shape[1]
    fig, axes = plt.subplots(1, n + 1, figsize=(3 * (n + 1), 3))
    axes[0].contourf(g1, g2, pred, alpha=0.3, cmap='coolwarm')
    axes[0].scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', s=8)
    axes[0].set_title('prediction')
    for k in range(n):
        axes[k + 1].imshow(hidden[:, k].reshape(g1.shape), origin='lower', cmap='magma', extent=[lo, hi, lo, hi])
        axes[k + 1].set_title(f'neuron {k}')
        axes[k + 1].axis('off')
    return fig


def live_network(model: MLP, lo: float, hi: float, X: np.ndarray = None, y: np.ndarray = None, f=None):
    # move the mouse over the LEFT plot, the network on the RIGHT updates live
    # 1 input: left = curve, mouse x is the input | 2 inputs: left = prediction map, mouse (x, y) is the input
    n_in = model.layers[0].weight.data.shape[0]
    fig, (ax_in, ax_net) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [2, 3]})

    if n_in == 1:
        xs = np.linspace(lo, hi, 300).reshape(-1, 1)
        if f is not None:
            ax_in.plot(xs, f(xs), 'k--', label='true')
        ax_in.plot(xs, forward_activations(model, xs)[-1], lw=2, label='network')
        ax_in.legend()
    else:
        g = np.linspace(lo, hi, 150)
        g1, g2 = np.meshgrid(g, g)
        pts = np.stack([g1.ravel(), g2.ravel()], axis=1)
        pred = np.argmax(forward_activations(model, pts)[-1], axis=1).reshape(g1.shape)
        ax_in.contourf(g1, g2, pred, alpha=0.3, cmap='coolwarm')
        if X is not None:
            ax_in.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', s=8)
    marker, = ax_in.plot([], [], 'o', color='orange', ms=14, markeredgecolor='k')
    ax_in.set_title('move the mouse here')

    # draw every line and node once; on mouse move we only recolour them (fast)
    sizes = [model.layers[0].weight.data.shape[0]] + [l.weight.data.shape[1] for l in model.layers]
    pos = [np.linspace(1, 0, n) if n > 1 else np.array([0.5]) for n in sizes]
    ax_net.set_facecolor('black'); ax_net.set_xticks([]); ax_net.set_yticks([])
    lines = []
    for l in range(len(model.layers)):
        lines.append([[ax_net.plot([l, l + 1], [pos[l][i], pos[l + 1][j]])[0]
                       for j in range(sizes[l + 1])] for i in range(sizes[l])])
    nodes = [ax_net.scatter([l] * n, pos[l], s=400, edgecolors='white', zorder=2) for l, n in enumerate(sizes)]
    out_text = [ax_net.text(len(sizes) - 1 + 0.1, p, '', color='white', va='center') for p in pos[-1]]
    ax_net.set_xlim(-0.3, len(sizes) - 0.4)

    def update(x: np.ndarray):
        acts = [a[0] for a in forward_activations(model, x.reshape(1, -1))]
        for l, layer in enumerate(model.layers):
            push = acts[l][:, None] * layer.weight.data
            biggest = np.abs(push).max() + 1e-12
            for i in range(sizes[l]):
                for j in range(sizes[l + 1]):
                    s = abs(push[i, j]) / biggest
                    lines[l][i][j].set(lw=4 * s, alpha=s, color='tab:blue' if push[i, j] > 0 else 'tab:red')
        for l, a in enumerate(acts):
            bright = np.clip(np.abs(a) / (np.abs(a).max() + 1e-12), 0, 1)
            nodes[l].set_facecolors(np.stack([bright] * 3, axis=1))
        for t, v in zip(out_text, acts[-1]):
            t.set_text(f'{v:.2f}')
        fig.canvas.draw_idle()

    def on_move(event):
        if event.inaxes is not ax_in:
            return
        if n_in == 1:
            x = np.array([event.xdata])
            marker.set_data([event.xdata], [forward_activations(model, x.reshape(1, -1))[-1][0, 0]])
        else:
            x = np.array([event.xdata, event.ydata])
            marker.set_data([event.xdata], [event.ydata])
        update(x)

    fig.canvas.mpl_connect('motion_notify_event', on_move)
    update(np.full(n_in, (lo + hi) / 2))
    fig._live_update = update
    return fig