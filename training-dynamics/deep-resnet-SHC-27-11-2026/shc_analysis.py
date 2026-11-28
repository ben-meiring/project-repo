"""Reproduce the fixed-data ResNet loss trajectories and SHC.

Consolidated reproduction driver, based on the original NumPy training code.
No temporal interpolation or smoothing other than the covariance window.
"""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
import argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def train(x, y, depth=64, width=64, scale=1., seed=0, lr=.001,
          steps=5000, optimizer='adam', output_scale=None, decay_step=8000,
          decay_factor=.2, record_every=0):
    rng = np.random.default_rng(seed)
    p = np.zeros((depth, 5 * width + 2))
    p[:, :2*width] = scale * rng.normal(size=(depth, 2*width)) / np.sqrt(2)
    p[:, 3*width:5*width] = (scale if output_scale is None else output_scale) * rng.normal(size=(depth, 2*width)) * .02
    initial = p.copy()
    m = np.zeros_like(p)
    v = m.copy()
    target = np.c_[1.5*y, np.zeros(len(y))]
    losses = np.empty((steps+1, len(y)))
    snapshots, snapshot_steps = [], []

    def unpack(a):
        return a[:2*width].reshape(2, width), a[2*width:3*width], a[3*width:5*width].reshape(width, 2), a[5*width:]

    for step in range(steps+1):
        h = x.copy()
        cache = []
        for a in p:
            A, b, B, c = unpack(a)
            u = np.tanh(h@A+b)
            cache.append((h, u))
            h = h + (u@B+c)/depth
        err = h-target
        losses[step] = np.mean(err**2, axis=1)
        if record_every and (step % record_every == 0 or step == steps):
            snapshots.append(np.array([hh for hh, _ in cache]+[h]))
            snapshot_steps.append(step)
        if step == steps:
            break
        grad = np.empty_like(p)
        dh = 2*err/err.size
        for l in range(depth-1, -1, -1):
            A, b, B, c = unpack(p[l])
            hh, u = cache[l]
            dv = dh/depth
            da = (dv@B.T)*(1-u*u)
            grad[l] = np.r_[(hh.T@da).ravel(), da.sum(0), (u.T@dv).ravel(), dv.sum(0)]
            dh = dh+da@A.T
        if optimizer == 'adam':
            m = .9*m+.1*grad
            v = .999*v+.001*grad*grad
            rate = lr if step < decay_step else lr*decay_factor
            p -= rate*(m/(1-.9**(step+1)))/(np.sqrt(v/(1-.999**(step+1)))+1e-8)
        else:
            p -= lr*grad
    return dict(losses=losses, params=p, initial_params=initial,
                snapshots=np.array(snapshots), snapshot_steps=np.array(snapshot_steps))


def spectral_heat_capacity(losses, window=3, save_covariances=False):
    """Population temporal covariance; SHC includes all N eigenvalues."""
    if window < 3 or window % 2 == 0 or window > len(losses):
        raise ValueError('window must be odd, >=3 and <= number of checkpoints')
    n = losses.shape[1]
    # The small Gram matrix has the same nonzero eigenvalues as the 2RDM.
    a = np.lib.stride_tricks.sliding_window_view(losses, window, axis=0)
    a = a - a.mean(axis=-1, keepdims=True)
    gram = a.transpose(0, 2, 1)@a/window
    tr = np.trace(gram, axis1=1, axis2=2)
    shc = np.sum(gram**2, axis=(1, 2))/n-tr**2/n**2
    result = dict(shc=np.maximum(shc, 0), time=np.arange(window//2, len(losses)-window//2))
    if save_covariances:
        result['covariances'] = a@a.transpose(0, 2, 1)/window
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['blobs', 'crescents'], default='crescents')
    p.add_argument('--depth', type=int, default=64)
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--init-scale', type=float, default=1.)
    p.add_argument('--output-init-scale', type=float)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--optimizer', choices=['adam', 'gd'], default='adam')
    p.add_argument('--window', type=int, default=3)
    p.add_argument('--decay-step', type=int, default=8000)
    p.add_argument('--decay-factor', type=float, default=.2)
    p.add_argument('--record-every', type=int, default=0)
    p.add_argument('--save-covariances', action='store_true')
    p.add_argument('--output', type=Path, default=Path('runs/shc.npz'))
    args = p.parse_args()
    d = np.load(ROOT/'output/classification_2d'/f'{args.dataset}.npz')
    result = train(d['inputs'], d['labels'], args.depth, args.width,
                   args.init_scale, args.seed, args.lr, args.steps, args.optimizer,
                   args.output_init_scale, args.decay_step, args.decay_factor, args.record_every)
    result.update(spectral_heat_capacity(result['losses'], args.window, args.save_covariances))
    result.update(inputs=d['inputs'], labels=d['labels'],
                  lr=args.lr, depth=args.depth, width=args.width, seed=args.seed,
                  window=args.window, optimizer=args.optimizer, init_scale=args.init_scale)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6), layout='constrained')
    axes[0].semilogy(np.arange(len(result['losses'])), result['losses'].mean(axis=1))
    axes[0].set_ylabel('Training MSE')
    axes[1].semilogy(result['time'], result['shc']/max(result['shc'].max(), np.finfo(float).tiny))
    axes[1].set_ylabel('Normalized SHC')
    axes[1].set_xlabel('Optimizer updates')
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(args.output.with_suffix('.png'), dpi=150)
    print('saved', args.output, 'final MSE', result['losses'][-1].mean())


if __name__ == '__main__':
    main()
