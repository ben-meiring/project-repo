# Feature-learning transitions in ResNets

## 1. Setup and initialization dependence

64-layer, width-64 tanh ResNet, trained on 64 samples (blobs or two crescents) with class targets $(\pm1.5,0)$ and endpoint MSE. Residual updates scale as $1/L$; full-batch Adam uses learning rate $10^{-3}$ in the baseline. The initialization multiplier $\sigma$ scales both weight matrices of each residual block relative to the original initialization.

Following [Hennick & Corlouer](https://arxiv.org/abs/2603.29805), define the temporal covariance of per-sample losses and the spectral heat capacity:

$$C_{ij}(t)=\operatorname{Cov}_{s\in W_t}[\ell_i(s),\ell_j(s)],\qquad S(t)=\frac{\operatorname{tr} C^2}{N}-\frac{(\operatorname{tr} C)^2}{N^2}.$$

For a narrow centered window of temporal variance $v_W$,

$$S(t)\simeq\frac{N-1}{N^2}v_W^2\|\dot{\boldsymbol\ell}(t)\|^4.$$

The crescents exhibit a secondary SHC peak absent in the blobs. At small initialization, learning approaches an affine-loss plateau (MSE $\simeq0.433$) before nonlinear feature learning begins. At $\sigma=0.1$, the late peak moves from update 206 to 779 with little change in absolute width (27.2 vs. 25.8 updates). At $\sigma=10^{-6}$ it becomes much sharper, but is not learning-rate converged.

![Initialization sweep: affine plateau, delayed nonlinear peak and LR sensitivity.](figures/shc_small_initialization.png)

## 2. What changes at the transition?

The SHC peak coincides closely with the onset of linear separability of the hidden representations. This was tested using the signed gap between the convex hulls of the two classes, across depth and training time.

| Optimizer | SHC peak | First class separability |
|:--|--:|--:|
| Adam ($\eta=10^{-3}$) | 206 | 204 |
| GD ($\eta=1$) | 130 | 133 |

![SHC, convex-hull gap and downstream affine-fit error. Dashed lines indicate the SHC peak.](figures/resnet_separability_shc.png)

Class separability spreads backward through depth after the transition. This is not the same as dynamical mode decoupling, and does not establish a deep-linear reduction.

Increasing width to 1024 or depth to 512 did not systematically sharpen the relative peak width in the tested settings. These are finite, primarily single-seed sweeps; initialization appears to be the more promising limit.

## 3. Peak models and the small-initialization limit

A generalized [Saxe](https://arxiv.org/abs/1312.6120) equation, $\dot a=b a^\alpha(s-a)$, fits the central GD peak very well ($R^2\simeq0.999$), but even a Gaussian gives $R^2\simeq0.989$. On a logarithmic scale, all tested single-mode profiles underestimate the falling tail. The peak fit is not compelling evidence for the mechanism.

![Fits to the central three decades of the GD peak, extrapolated to the tails.](figures/gd_shc_log_core_extrapolation.png)

**Conjecture.** After isolating the late peak and centering training time at its maximum $t_*(\sigma)$, the normalized SHC converges weakly to a delta function:

$$\frac{S_{\mathrm{late}}(t+t_*(\sigma);\sigma)}{\int S_{\mathrm{late}}(u;\sigma)\,du}\rightharpoonup\delta(t),\qquad\sigma\to0.$$

A narrower peak in relative time alone is insufficient. The main next experiment is to establish LR convergence at each initialization scale, specify the time coordinate, and measure absolute width, integrated peak area and the evolution of a structural order parameter. A discontinuous order parameter would provide stronger evidence for a first-order dynamical transition.

*Provenance:* numerical results and figures are from the original experiment archive and subsequent sweeps; not all intermediate sweep arrays are available. The delta limit is a conjecture, not an established result.

## Project files

- `output/optimization_strings_dense/`: original training and rendering scripts, run metadata, and (in the separate checkpoint archive) the saved trajectories, weights and NTKs. The baseline Adam schedule reduces LR to $2\times10^{-4}$ after update 8000.
- `output/classification_2d/`: original fixed datasets. `output/regime_ensemble/`: original reference checkpoints for rendering checks.
- `gd_analysis/`: GD reproduction and tail-fitting scripts, with the original numerical operations and local relative file paths.
- `figures/`, `animations/`, `data/`: archived figures, GIFs and numerical results.

**Import status:** binary figures, datasets, GIFs and checkpoints are in the two project ZIP archives and have not yet been uploaded to this repository. Extract the archives into the repository root to restore the relative paths.

Install requirements.txt; from this project directory, run python gd_analysis/retrain.py 1.0 and python gd_analysis/fit.py for the GD analysis, or python output/optimization_strings_dense/train.py and python output/optimization_strings_dense/render.py for the original run and animation. These relocated scripts have not been rerun after packaging; code for all later sweeps is not available.
