# Feature-learning transitions in deep ResNets

We investigate how nonlinear features emerge during optimization, using the spectral heat capacity (SHC) of sample losses as a diagnostic of learning transitions, following [Hennick & Corlouer](https://arxiv.org/abs/2603.29805).

**Setup.** A 64-layer, width-64 tanh ResNet maps 64 two-dimensional samples (blobs or crescents) to class targets $(\pm1.5,0)$. Residual increments scale as $1/L$. All new plots use full-batch Adam at fixed $\eta=2.5\times10^{-4}$, seed 0, and time $\tau=n\eta/10^{-3}$. The initialization multiplier $\sigma$ scales both weight matrices in each block.

For the vector of individual losses $\ell_i$, define the 2RDM over a time window $W$ and its SHC:

$$
C_{ij}=\langle\ell_i\ell_j\rangle_W-\langle\ell_i\rangle_W\langle\ell_j\rangle_W
$$

$$
S=\frac{1}{N}\sum_{i,j}C_{ij}^2-\left(\frac{1}{N}\sum_i C_{ii}\right)^2.
$$

For a narrow centered window with temporal variance $v_W$,

$$
S\simeq\frac{N-1}{N^2}v_W^2\|\dot{\boldsymbol{\ell}}\|^4.
$$

## Initialization dependence

The crescents approach an affine-loss plateau ($\mathrm{MSE}\simeq0.433$) before learning nonlinear features. Reducing initialization delays the late SHC peak and narrows its absolute width (18.6 to 4.7 in $\tau$ across the displayed sweep).

![Training loss and SHC for four initialization scales](figures/init_sweep.svg)

The window spans two units of $\tau$ (nine checkpoints); SHC is divided by $v_W^2$ to remove the leading window dependence. At the smallest scale, halving LR substantially changes the peak, so this is not yet a converged small-initialization limit.

### Training animations

Fixed-LR Adam runs at the same learning rate as the plots above, with adaptive playback of recorded trajectories.

| σ = 1 | σ = 0.1 | σ = 0.01 |
|:--:|:--:|:--:|
| <img src="animations/crescent_strings_sigma_standard.gif" width="230" alt="Standard initialization"> | <img src="animations/crescent_strings_sigma_0p1.gif" width="230" alt="Small initialization"> | <img src="animations/crescent_strings_sigma_0p01.gif" width="230" alt="Smallest initialization"> |

## What changes at the transition?

In the standard run, class representations first become linearly separable at $\tau\simeq190$, close to the SHC maximum at $\tau=191.75$. Separability subsequently propagates backward through depth. The affine-fit error measures the relative RMS residual of an affine map from hidden states to final outputs.

<p align="center"><img src="figures/adam_transition.svg" width="820" alt="Adam SHC, signed convex-hull gap, and downstream affine-fit error"></p>

Class separability does not by itself establish linear or decoupled learning dynamics.

## Peak models and the small-initialization limit

For a balanced scalar mode of a deep linear network, [Saxe et al.](https://arxiv.org/abs/1312.6120) write $a=\prod_{j=1}^L w_j$; with squared loss $(s-a)^2/2$ and balanced positive weights, $\partial a/\partial w_j=a^{1-1/L}$. Gradient flow gives

$$
\frac{da}{dt}=L a^{2-2/L}(s-a).
$$

For a scalar mode of a deep linear residual network (DLRN), with $a=\prod_j(1+b_j/L)$ and independent residual-block parameters $\theta_j$, the corresponding exact equation in $T=t/L$ is

$$
\frac{da}{dT}=a^2(s-a)D,\qquad
D=\frac{1}{L}\sum_j\frac{\|\nabla_{\theta_j}b_j\|^2}{(1+b_j/L)^2}.
$$

For direct scalar residual weights $b_j=\theta_j$ of bounded size, $D\to1$ as $L\to\infty$; for general block parameterizations it need not be constant.

As a phenomenological model, take $\dot a=b a^\alpha(s-a)$. With a fixed dominant loss mode $q\propto(s-a)^2$, the narrow-window SHC is proportional to $[a^\alpha(s-a)^2]^4$. The generalized Saxe curve fits the Adam peak well ($\alpha\simeq2.69$, $R^2\simeq0.9984$), but fails to capture the long falling tail.

![Normalized SHC and logarithmic tail, same generalized Saxe fit](figures/saxe_peak_and_tail.svg)

**Conjecture.** Isolate the late peak, center at its maximum $\tau_*(\sigma)$, and normalize its area. Does the result converge weakly to a delta function?

$$
\frac{S_{\mathrm{late}}(\tau+\tau_*(\sigma);\sigma)}
{\int S_{\mathrm{late}}(u;\sigma)\,du}
\to\delta(\tau),\qquad \sigma\to0.
$$

<p align="center"><img src="figures/conjecture_delta_plot.svg" width="660" alt="Centered area-normalized late SHC at four initialization scales"></p>

The late peak is isolated by integrating from the preceding plateau minimum to the end of training. Its area-normalized height increases from 0.044 to 0.147 as the initialization multiplier decreases from 0.1 to 0.01, while its FWHM drops from 18.6 to 4.7 scaled-time units. No horizontal rescaling is applied.

This requires vanishing absolute peak width in a specified time coordinate and a learning-rate convergence check; the current evidence is suggestive, not conclusive.

## Reproduction

Run from this directory:

```bash
pip install -r requirements.txt
python run_revision.py
python run_revision.py --lr 0.000125 --scales 0.1 0.01 --skip-baseline
python analyze_revision.py
node render_figures.js
python plot_delta.py
python render_animations.py
```

Input datasets are in `output/classification_2d/`; the sweep imports the original initialization and block definitions from `output/optimization_strings_dense/train.py`. The fixed-LR sweep and the half-LR check are summarized in [results/summary.json](results/summary.json); figure coordinates are stored in results/plot_data.json. Dense run arrays are regenerated locally in runs/ rather than committed.
