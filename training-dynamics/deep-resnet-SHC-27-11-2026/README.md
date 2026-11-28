# Feature-learning transitions in deep ResNets

At what point during training does a ResNet learn a nonlinear feature? We study this on a simple classification problem, using the spectral heat capacity (SHC) introduced by [Hennick & Corlouer](https://arxiv.org/abs/2603.29805). In particular, we want to know what happens to the transition as we take the initialization scale to zero.

**Setup.** We train a ResNet of depth $L=64$ and width 64 on $N=64$ two-dimensional samples, with MSE loss and class targets $(\pm1.5,0)$. Each residual block takes the form

$$
h_{j+1}=h_j+\frac{1}{L}f_j(h_j),
$$

where $f_j$ is a two-layer MLP with tanh activation. We use full-batch Adam at fixed $\eta=2.5\times10^{-4}$, seed 0, and measure training time in units $\tau=n\eta/10^{-3}$, where $n$ is the number of optimizer updates. The initialization multiplier $\sigma$ scales both weight matrices in each block relative to the standard initialization. The experiments below use the crescent dataset.

Let $\ell_i(\tau)$ be the loss of the $i$th training sample. Following Hennick & Corlouer, we compute the temporal covariance of the sample losses (the 2RDM) over a window $W$ and define SHC as the variance of its eigenvalues:

$$
C_{ij}=\langle\ell_i\ell_j\rangle_W-\langle\ell_i\rangle_W\langle\ell_j\rangle_W
$$

$$
S=\frac{1}{N}\sum_{i,j}C_{ij}^2-\left(\frac{1}{N}\sum_i C_{ii}\right)^2.
$$

A large SHC means that loss variation is concentrated in one or a few collective directions in sample-loss space, with appreciable variance along those directions. For a narrow centered window with temporal variance $v_W$, the covariance is approximately rank one, giving

$$
S\simeq\frac{N-1}{N^2}v_W^2\|\dot{\boldsymbol{\ell}}\|^4.
$$

In this limit the SHC measures how fast the vector of sample losses is changing. We therefore expect a peak when the network learns a feature that rapidly reduces the loss, although a peak alone does not establish a phase transition.

## Initialization dependence

The two crescents are not linearly separable, so an affine map $h=Ax+b$ cannot send every sample to its class target. The best such map has MSE $\simeq0.433$. At small initialization the network initially approaches this loss, then escapes the plateau as it learns a nonlinear feature. As we reduce $\sigma$ from 0.1 to 0.01, the late SHC peak occurs later and its width at half maximum decreases from 18.6 to 4.7 units of $\tau$.

![Training loss and SHC for four initialization scales](figures/init_sweep.svg)

The window spans two units of $\tau$ (nine checkpoints); SHC is divided by $v_W^2$ to remove the leading window dependence. At the smallest scale, halving LR substantially changes the peak, so this is not yet a converged small-initialization limit.

### Training animations

Synchronized full-training trajectories for σ = 1, 0.1 and 0.01, at the same fixed Adam learning rate as the plots. All three cover τ = 0–1700 in 11 seconds, with a shared training clock and a short final hold.

![Synchronized 11-second training animation](animations/resnet_full_training_preview_11s.gif)

## What changes at the transition?

Can we relate the SHC peak to what the network is doing? We compute the signed gap between the two class convex hulls at each depth; a positive gap means the classes are linearly separable. For $\sigma=1$, separability first appears at $\tau\simeq190$, close to the SHC maximum at $\tau=191.75$, and subsequently propagates backward through the network. We also measure how well an affine map from each layer's activations to the final outputs fits those outputs (relative RMS error).

<p align="center"><img src="figures/adam_transition.svg" width="820" alt="Adam SHC, signed convex-hull gap, and downstream affine-fit error"></p>

Class separability does not by itself establish linear or decoupled learning dynamics.

## Peak models and the small-initialization limit

A useful toy model for feature learning is the deep linear network of [Saxe et al.](https://arxiv.org/abs/1312.6120). For whitened inputs, $s$ is a singular value of the input-output correlation matrix, and $a$ is the amplitude of the corresponding learned mode of the end-to-end map. If the modes decouple, $a=\prod_{j=1}^L w_j$, where $w_j$ is the weight in that mode at layer $j$.

For squared loss $(s-a)^2/2$ and balanced positive weights, $\partial a/\partial w_j=a^{1-1/L}$. Squaring this sensitivity and summing over layers gives the gradient-flow equation

$$
\frac{da}{dt}=L a^{2-2/L}(s-a).
$$

For a scalar mode of a deep linear residual network (DLRN), with $a=\prod_j(1+b_j/L)$ and independent residual-block parameters $\theta_j$, the corresponding exact equation in $T=t/L$ is

$$
\frac{da}{dT}=a^2(s-a)D,\qquad
D=\frac{1}{L}\sum_j\frac{\|\nabla_{\theta_j}b_j\|^2}{(1+b_j/L)^2}.
$$

For direct scalar residual weights $b_j=\theta_j$ of bounded size, $D\to1$ as $L\to\infty$; for general block parameterizations it need not be constant.

We do not expect the linear model to describe the entire ResNet. The question is whether, near the transition, we can describe the learning of the nonlinear feature by a single effective mode with similar dynamics. As a toy model, take $\dot a=b a^\alpha(s-a)$, with $b$ and $\alpha$ free. If the loss variation is dominated by a fixed direction with amplitude $q\propto(s-a)^2$, the narrow-window SHC is proportional to $\dot q^4$, hence to $[a^\alpha(s-a)^2]^4$.

This fits the central Adam peak well ($\alpha\simeq2.69$, $R^2\simeq0.9984$), but misses the long falling tail. We have fitted a curve, not derived the nonlinear learning dynamics from gradient flow (and our optimizer is Adam).

![Normalized SHC and logarithmic tail, same generalized Saxe fit](figures/saxe_peak_and_tail.svg)

**Conjecture.** Isolate the late peak, center at its maximum $\tau_*(\sigma)$, and normalize its area. Does the result converge weakly to a delta function?

$$
\frac{S_{\mathrm{late}}(\tau+\tau_*(\sigma);\sigma)}
{\int S_{\mathrm{late}}(u;\sigma)\,du}
\to\delta(\tau),\qquad \sigma\to0.
$$

<p align="center"><img src="figures/conjecture_delta_plot.svg" width="660" alt="Centered area-normalized late SHC at four initialization scales"></p>

The late peak is isolated by integrating from the preceding plateau minimum to the end of training. Its area-normalized height increases from 0.044 to 0.147 as the initialization multiplier decreases from 0.1 to 0.01, while its FWHM drops from 18.6 to 4.7 scaled-time units. No horizontal rescaling is applied.

The width must vanish in absolute training time, not just relative to the time at which the peak occurs. We still need to check convergence with respect to the learning rate and covariance window as we reduce the initialization scale.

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
