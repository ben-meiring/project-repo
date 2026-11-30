# Geometric learning laws in deep residual networks

**Research notes — 29 November 2026**

We want to understand how supervision imposed exclusively at the output boundary produces geometric changes throughout the network. In particular, class activations appear to contract at progressively earlier depths during training, even though intermediate representations are not supervised.

We derive two related learning laws: one governing the accumulated canonical work $`W`$, and another governing the contraction of within-class activation volume $`\mathcal A`$. No explicit geometric regularizer is introduced.

## 1. Motivating experiments

The original model is a 64-block tanh ResNet of residual-stream dimension $`d=2`$ and hidden width 64, trained on 64 crescent samples using full-batch Adam and squared endpoint loss:

```math
h_i^{(k+1)}=h_i^{(k)}+\frac{1}{64}
\left[B_k\tanh(A_kh_i^{(k)}+b_k)+c_k\right].
```

For the two-class task, targets are $`(\pm1.5,0)`$. For the single-class control, all samples share the target $`(1.5,0)`$; the blue and pink colors still distinguish the original input groups, not different targets.

The contraction front moves backwards even with only one class, so preserving class separation is not necessary for the phenomenon. It also moves backwards in a directly parameterized deep linear residual network (DLRN),

```math
h_i^{(k+1)}=h_i^{(k)}+\frac{1}{64}(U_kh_i^{(k)}+c_k),
```

initialized with $`U_k(0)=B_k(0)A_k(0)`$ from the same $`\sigma=2`$ initialization.

### Nonlinear ResNet: single-class control

![Single-class tanh ResNet, 120,000 Adam updates](animations/k1_nonlinear_120k.gif)

### Direct DLRN: single-class control

![Single-class directly parameterized linear ResNet, 120,000 Adam updates](animations/k1_dlrn_120k.gif)

These are the original full inference-trajectory animations from the 120,000-update experiments, showing all 64 samples at all 65 depth nodes, with fixed 3D camera and axes, logarithmic within-class variance profiles and training loss. The nonlinear GIF has 141 frames at 919 × 610 pixels; the DLRN GIF has 100 frames at 902 × 595 pixels. The dashed curve in the DLRN plot shows the corresponding nonlinear run. The black cross marks the common output target. Frame spacing is not proportional to training time. These are experimental Adam runs, whereas the learning identities below are derived for Euclidean gradient flow.

| Adam updates | DLRN loss | DLRN quarter-variance depth (interpolated) |
|---:|---:|---:|
| 12,000 | $`1.99\times10^{-2}`$ | 0.413 |
| 48,000 | $`4.11\times10^{-7}`$ | 0.249 |
| 120,000 | $`2.35\times10^{-8}`$ | 0.138 |

The nonlinear single-class run reaches loss $`9.72\times10^{-11}`$, with a quarter-variance front near $`\ell=0.09`$ at 120,000 updates.

A complementary freezing experiment for the original two-class nonlinear network compared 1,000 additional Adam updates when only the final few layers were trainable (all other layers frozen, original MSE objective). At the 120,000-step checkpoint, the measured variance reductions were 0.21% (last layer), 0.44% (last four), 0.71% (last sixteen), and 19.60% (all 64). The geometric front alone does not identify the depth at which learning takes place.

Related earlier experiments, code and the full-resolution training animation are in the [ResNet feature-learning transitions project](../../training-dynamics/deep-resnet-SHC-27-11-2026/README.md) ([original training animation](../../training-dynamics/deep-resnet-SHC-27-11-2026/animations/resnet_full_training_preview_11s.gif)).

## 2. Continuous-depth formulation

Consider a ResNet in the continuous-depth limit,

```math
\boxed{\partial_\ell h_i=f(h_i,\theta_\ell)}
```

where $`\ell\in[0,1]`$ is network depth, $`\tau`$ is optimization time, and $`i`$ labels a sample. The parameter fields are independently trainable across depth; the continuous optimization-time normalization is chosen so that Euclidean gradient flow is defined with respect to the $`L^2(d\ell)`$ parameter metric.

The input boundary condition is fixed,

```math
h_i(0,\tau)=x_i,
```

and the objective depends exclusively on the output boundary:

```math
\mathcal L(\tau)=\frac12\left\langle
\|h_i(1,\tau)-T_i\|^2
\right\rangle_i.
```

Angle brackets denote averaging over the training samples, primes denote depth derivatives, and dots denote optimization-time derivatives.

## 3. Hamiltonian formulation

Define the downstream sensitivity matrix and endpoint residual,

```math
M_i(\ell)=\frac{\partial h_i(1)}{\partial h_i(\ell)},
\qquad r_i=T_i-h_i(1).
```

The canonical momentum is

```math
\boxed{p_i(\ell)=M_i(\ell)^T r_i.}
```

For a perturbation inserted at depth $`\ell`$, with subsequent parameters fixed, it measures the negative loss sensitivity:

```math
\delta\mathcal L=-\langle p_i^T\delta h_i\rangle_i.
```

Introduce the Hamiltonian

```math
\boxed{\mathcal H_i(h_i,p_i,\theta_\ell)=p_i^Tf_i.}
```

Hamilton's equations reproduce forward propagation and the adjoint equation:

```math
\begin{aligned}
h_i'&=\frac{\partial\mathcal H_i}{\partial p_i}=f_i,\\
p_i'&=-\frac{\partial\mathcal H_i}{\partial h_i}=-(D_hf_i)^Tp_i.
\end{aligned}
```

These have boundary conditions at opposite ends of the network:

```math
h_i(0)=x_i,\qquad p_i(1)=r_i.
```

### 3.1 Conserved pairing

An infinitesimal activation perturbation propagating through a fixed network satisfies

```math
\delta h_i'=D_hf_i\,\delta h_i.
```

Consequently,

```math
\begin{aligned}
\partial_\ell(p_i^T\delta h_i)
&=(p_i')^T\delta h_i+p_i^T\delta h_i'\\
&=-p_i^TD_hf_i\,\delta h_i+p_i^TD_hf_i\,\delta h_i\\
&=0.
\end{aligned}
```

Thus

```math
\boxed{p_i^T\delta h_i=\text{constant along depth}.}
```

The downstream network can rotate, stretch or contract the perturbation, but cannot change its pairing with the canonical momentum.

## 4. Deriving the bulk learning law

Independent-layer Euclidean gradient flow gives

```math
\boxed{
\dot\theta_\ell=
\left\langle\frac{\partial\mathcal H_i}{\partial\theta_\ell}\right\rangle_i
=\left\langle(D_\theta f_i)^Tp_i\right\rangle_i.
}
```

Differentiating the forward equation with respect to optimization time gives

```math
\partial_\ell\dot h_i=D_hf_i\,\dot h_i+D_\theta f_i\,\dot\theta_\ell.
```

Unlike the freely propagating perturbation above, $`\dot h_i`$ receives additional contributions from the parameter updates at every layer.

Define the accumulated canonical work

```math
\boxed{
W(\ell,\tau)=\left\langle
\int_0^\tau p_i(\ell,s)^T\partial_s h_i(\ell,s)\,ds
\right\rangle_i.
}
```

Equivalently, $`W=\langle\int p_i^Tdh_i\rangle_i`$, evaluated along the optimization history at fixed depth. Its instantaneous rate is

```math
\partial_\tau W=\langle p_i^T\dot h_i\rangle_i.
```

Differentiating with respect to depth,

```math
\begin{aligned}
\partial_\ell\partial_\tau W
&=\langle(p_i')^T\dot h_i+p_i^T\dot h_i'\rangle_i\\
&=\langle-p_i^TD_hf_i\,\dot h_i+p_i^TD_hf_i\,\dot h_i
+p_i^TD_\theta f_i\,\dot\theta_\ell\rangle_i\\
&=\left\langle
\frac{\partial\mathcal H_i}{\partial\theta_\ell}
\right\rangle_i^T\dot\theta_\ell.
\end{aligned}
```

The first two terms cancel by the same mechanism as the conserved pairing. Substituting the gradient-flow equation,

```math
\boxed{\partial_\ell\partial_\tau W=\|\dot\theta_\ell\|^2\geq0.}
```

### 4.1 Boundary conditions and interpretation

Because the input activations are fixed, $`W(0,\tau)=0`$. At the output,

```math
\partial_\tau W(1,\tau)=\langle r_i^T\dot h_i(1)\rangle_i=-\dot{\mathcal L}.
```

Hence

```math
\boxed{W(1,\tau)=\mathcal L(0)-\mathcal L(\tau).}
```

Integrating the local learning law gives

```math
\boxed{
W(\ell,\tau)=\int_0^\ell du\int_0^\tau ds\,\|\dot\theta_u(s)\|^2.
}
```

Thus $`W`$ is monotonically increasing in both network depth and optimization time. The normalized learning density is

```math
\boxed{
\rho_{\rm learn}(\ell,\tau)=
\frac{\partial_\ell\partial_\tau W}{\partial_\tau W(1,\tau)}
=\frac{\|\dot\theta_\ell\|^2}{-\dot{\mathcal L}}.
}
```

It measures the depth distribution of instantaneous loss reduction (when the loss decreases strictly), and integrates to one. This is distinct from the geometric amount of contraction already achieved at a given depth.

## 5. Geometry of the activation distribution

Specialize to a directly parameterized affine DLRN:

```math
\partial_\ell h_i=U_\ell h_i+c_\ell.
```

For a single class, decompose the activations into a centroid and fluctuations,

```math
h_i=\mu+\xi_i,\qquad \langle\xi_i\rangle_i=0.
```

The relative dynamics are exactly

```math
\boxed{\partial_\ell\xi_i=U_\ell\xi_i.}
```

Define the covariance, variance and covariance volume,

```math
\Sigma(\ell,\tau)=\langle\xi_i\xi_i^T\rangle_i,
\qquad
V=\operatorname{Tr}\Sigma,
\qquad
\boxed{\mathcal A=\sqrt{\det\Sigma}.}
```

In two dimensions, $`\mathcal A`$ is proportional to the area of the covariance ellipse. In $`d`$ dimensions it is proportional to its $`d`$-dimensional volume. We assume full-rank input covariance so that the logarithm of the volume is defined; a finite smooth affine flow preserves this rank.

### 5.1 Evolution through depth

Differentiating the covariance,

```math
\begin{aligned}
\partial_\ell\Sigma
&=\langle\xi_i'\xi_i^T+\xi_i(\xi_i')^T\rangle_i\\
&=U_\ell\Sigma+\Sigma U_\ell^T.
\end{aligned}
```

Jacobi's identity gives

```math
\begin{aligned}
\partial_\ell\log\mathcal A
&=\frac12\operatorname{Tr}(\Sigma^{-1}\partial_\ell\Sigma)\\
&=\frac12\operatorname{Tr}(\Sigma^{-1}U_\ell\Sigma+U_\ell^T)\\
&=\operatorname{Tr}U_\ell.
\end{aligned}
```

Therefore,

```math
\boxed{\partial_\ell\log\mathcal A=\operatorname{Tr}U_\ell.}
```

This is the local geometric contraction rate. Negative trace means volume contraction, although it does not require contraction in every direction.

## 6. Evolution of the volume during learning

Consider the centered single-class learning regime, in which the centroid coincides with the target at the output:

```math
\mu(1,\tau)=T,\qquad
\mathcal L=\frac12V(1,\tau).
```

The derivations are exact in the centered model (e.g. a model of the fluctuations with centered loss). For the unconstrained affine network with ordinary MSE, the instantaneous centered identities hold whenever the output centroid equals the target; their integrated versions assume that this condition persists throughout the interval. Exact centering is not generally an invariant manifold of joint weight/bias gradient flow without additional conditions.

The endpoint residual and canonical momentum become

```math
r_i=-\xi_i(1),\qquad p_i(\ell)=-M_\ell^T\xi_i(1).
```

Since the network is affine, $`M_\ell`$ is sample-independent and

```math
\xi_i(1)=M_\ell\xi_i(\ell),
\qquad
\boxed{p_i=-M_\ell^TM_\ell\xi_i.}
```

The gradient-flow equation for the velocity matrix is

```math
\begin{aligned}
\dot U_\ell
&=\langle p_i h_i^T\rangle_i\\
&=\langle p_i\xi_i^T\rangle_i\\
&=-M_\ell^TM_\ell\Sigma_\ell.
\end{aligned}
```

In the second line we used $`\langle p_i\rangle_i=0`$; the bias update also vanishes instantaneously in this regime. Define

```math
\boxed{C_\ell=M_\ell^TM_\ell\Sigma_\ell.}
```

We have $`\dot U_\ell=-C_\ell`$. Taking an optimization-time derivative of the geometric equation,

```math
\partial_\tau\partial_\ell\log\mathcal A=\operatorname{Tr}\dot U_\ell
=-\operatorname{Tr}C_\ell.
```

The output covariance satisfies

```math
\Sigma_1=M_\ell\Sigma_\ell M_\ell^T.
```

Cyclicity of the trace therefore yields

```math
\operatorname{Tr}C_\ell=\operatorname{Tr}\Sigma_1=V(1,\tau).
```

The second central learning law is

```math
\boxed{
\partial_\tau\partial_\ell\log\mathcal A=-V(1,\tau).
}
```

**The rate at which local volume contraction strengthens is independent of depth.**

## 7. Relationship between $`W`$ and $`\log\mathcal A`$

The two bulk learning laws are governed by the same matrix:

```math
\boxed{
\begin{aligned}
\partial_\tau\partial_\ell W&=\|C_\ell\|_F^2,\\
\partial_\tau\partial_\ell\log\mathcal A&=-\operatorname{Tr}C_\ell,\\
C_\ell&=M_\ell^TM_\ell\Sigma_\ell.
\end{aligned}
}
```

The norm of the update determines the work density, while its trace determines the change in the local volume contraction rate.

### 7.1 Exact bulk–boundary relationship

Since the input covariance is fixed, integrating over depth gives

```math
\partial_\tau\log\mathcal A(\ell,\tau)=-\ell V(1,\tau).
```

Using

```math
V(1,\tau)=2\mathcal L(\tau)=2[\mathcal L(0)-W(1,\tau)],
```

we obtain

```math
\boxed{
\partial_\tau\log\mathcal A(\ell,\tau)
=-2\ell[\mathcal L(0)-W(1,\tau)].
}
```

Integrating again,

```math
\boxed{
\log\frac{\mathcal A(\ell,\tau)}{\mathcal A(\ell,0)}
=-2\ell\int_0^\tau[\mathcal L(0)-W(1,s)]\,ds.
}
```

The entire change in the class-volume profile is determined by the history of the boundary loss in the centered DLRN.

### 7.2 Local geometric bound

In $`d`$ activation dimensions, matrix Cauchy–Schwarz gives

```math
(\operatorname{Tr}C_\ell)^2=\langle I,C_\ell\rangle_F^2
\leq d\|C_\ell\|_F^2.
```

Hence

```math
\boxed{
\partial_\tau\partial_\ell W
\geq\frac1d
\left(\partial_\tau\partial_\ell\log\mathcal A\right)^2.
}
```

The exact orthogonal decomposition into the identity direction and trace-free directions is

```math
\boxed{
\partial_\tau\partial_\ell W
=\frac1d\left(\partial_\tau\partial_\ell\log\mathcal A\right)^2
+\left\|C_\ell-\frac{\operatorname{Tr}C_\ell}{d}I\right\|_F^2.
}
```

The first term is the work density associated with isotropic volume contraction. The second contains the remaining trace-free updates, including anisotropic deformation and, in general, a rotational component. For a scalar DLRN the second term vanishes identically.

An immediate boundary consequence is

```math
-\dot{\mathcal L}
=\int_0^1\|C_\ell\|_F^2\,d\ell
\geq\frac{4}{d}\mathcal L^2
```

in the centered DLRN.

## 8. Why the contraction front moves backwards

Define the accumulated contraction

```math
Q(\tau)=\int_0^\tau V(1,s)\,ds.
```

The geometric learning law implies

```math
\boxed{
\mathcal A(\ell,\tau)=\mathcal A(\ell,0)e^{-\ell Q(\tau)}.
}
```

Define the contraction front as the depth at which the volume has decreased by a factor $`q>1`$ **relative to the volume at that same depth at initialization**:

```math
\mathcal A(\ell_*,\tau)=\frac{\mathcal A(\ell_*,0)}{q}.
```

Then, once this threshold is reached somewhere in the network,

```math
\boxed{
\ell_*(\tau)=\frac{\log q}{\displaystyle\int_0^\tau V(1,s)\,ds}.
}
```

This is a parameter-free prediction in terms of the loss history. It is a volume-front prediction, not necessarily a trace-variance-front prediction in anisotropic dimensions. For the experimental variance threshold, the two coincide in the scalar model and can be compared approximately in higher dimensions if the covariance shape remains stable.

### 8.1 Exact scalar solution

For a scalar centered DLRN, the local work equation becomes

```math
\partial_\tau\partial_\ell W=V(1,\tau)^2.
```

Integrating over depth and using the output boundary condition,

```math
-\dot{\mathcal L}=4\mathcal L^2,
\qquad
\boxed{\mathcal L(\tau)=
\frac{\mathcal L(0)}{1+4\mathcal L(0)\tau}.}
```

Here the time origin is the beginning of the centered regime. With identity initialization of the centered dynamics,

```math
\boxed{\frac{V(\ell,\tau)}{V(0)}
=[1+2V(0)\tau]^{-\ell}.}
```

Defining the quarter-variance contraction front by $`V(\ell_*,\tau)=V(0)/4`$,

```math
\boxed{
\ell_*(\tau)=\frac{\log4}{\log[1+2V(0)\tau]}
\sim\frac{1}{\log\tau}.
}
```

The front moves backwards through the network because the contractions accumulate multiplicatively through depth, even when every layer strengthens its local volume contraction at the same rate. No layerwise saturation or preference for earlier learning is needed for this effect in the scalar model.

## 9. Generalization to the nonlinear ResNet

Consider the original velocity field,

```math
f(h)=B_\ell\tanh(A_\ell h+b_\ell)+c_\ell.
```

Within a sufficiently localized class, the relative dynamics are approximately linear,

```math
\partial_\ell\xi_i\simeq U_\ell\xi_i,
\qquad U_\ell=B_\ell D_\ell A_\ell,
```

where

```math
D_\ell=\operatorname{diag}\left[
\operatorname{sech}^2(A_\ell\mu+b_\ell)
\right].
```

It is not necessary that the preactivations are small: it is sufficient that the samples within a class experience approximately the same activation derivatives. If these derivatives vary slowly over training, we can first investigate a centered factorized linear surrogate with $`D_\ell`$ frozen.

### 9.1 The parameterization operator

In the centered surrogate, Euclidean gradient flow on the factors gives

```math
\begin{aligned}
\dot B_\ell&=-C_\ell A_\ell^T D_\ell,\\
\dot A_\ell&=-D_\ell B_\ell^T C_\ell.
\end{aligned}
```

Consequently,

```math
\begin{aligned}
\dot U_\ell&=\dot B_\ell D_\ell A_\ell+B_\ell D_\ell\dot A_\ell\\
&=-C_\ell A_\ell^TD_\ell^2A_\ell-B_\ell D_\ell^2B_\ell^TC_\ell.
\end{aligned}
```

Define the parameterization operator

```math
\boxed{
\mathcal P_\ell(C)=B_\ell D_\ell^2 B_\ell^TC
+CA_\ell^TD_\ell^2A_\ell.
}
```

It is self-adjoint and positive semidefinite in the Frobenius inner product, since

```math
\langle C,\mathcal P_\ell(C)\rangle_F
=\|D_\ell B_\ell^TC\|_F^2+\|CA_\ell^TD_\ell\|_F^2.
```

Thus it is the effective parameter-to-velocity response (the pullback through the factorization), with

```math
\dot U_\ell=-\mathcal P_\ell(C_\ell).
```

Our two laws generalize to

```math
\boxed{
\begin{aligned}
\partial_\tau\partial_\ell W
&=\langle C_\ell,\mathcal P_\ell(C_\ell)\rangle_F,\\
\partial_\tau\partial_\ell\log\mathcal A
&=-\operatorname{Tr}\mathcal P_\ell(C_\ell).
\end{aligned}
}
```

Unlike the direct DLRN, the trace is no longer forced to be depth-independent. The parameterization can redistribute contraction efficiency across depth.

### 9.2 Generalized geometric bound

Cauchy–Schwarz in the positive-semidefinite form induced by $`\mathcal P_\ell`$ gives

```math
\langle I,\mathcal P_\ell(C_\ell)\rangle_F^2
\leq \langle I,\mathcal P_\ell(I)\rangle_F
\langle C_\ell,\mathcal P_\ell(C_\ell)\rangle_F.
```

Since

```math
\langle I,\mathcal P_\ell(I)\rangle_F=
\|B_\ell D_\ell\|_F^2+\|D_\ell A_\ell\|_F^2,
```

we have, when this denominator is positive,

```math
\boxed{
\partial_\tau\partial_\ell W
\geq
\frac{(\partial_\tau\partial_\ell\log\mathcal A)^2}
{\|B_\ell D_\ell\|_F^2+\|D_\ell A_\ell\|_F^2}.
}
```

The denominator gives the explicit role of local weights and activation derivatives in converting learning work into changes in the volume contraction rate.

For the actual tanh network, differentiating $`U_\ell=B_\ell D_\ell A_\ell`$ also produces $`B_\ell\dot D_\ell A_\ell`$, and finite within-class spread produces higher-order corrections. Shared parameters across classes additionally couple the class-specific update equations. The frozen-$`D_\ell`$, centered single-class expressions are exact for the surrogate, not exact identities for unrestricted nonlinear training. Even in the surrogate the trace of $`\mathcal P_\ell(C_\ell)`$ need not be positive in every anisotropic configuration.

## 10. Interpretation and next steps

| Quantity | Interpretation |
|---|---|
| $`W`$ | Accumulated canonical learning work |
| $`-\log\mathcal A`$ | Geometric compression of the activation cloud |
| $`\mathcal P_\ell`$ | Local parameterization-dependent response |

The central result is that the parameterization mediates the conversion of learning work into geometric contraction. In the direct DLRN this has a particularly simple form: the trace of the learning update is fixed by the boundary variance. In the factorized surrogate the weights and activation pattern enter explicitly, making a depth-dependent learning response possible.

The immediate research tasks are to test the volume-front prediction under full-batch gradient flow (rather than Adam), compare it with the variance front in the anisotropic two-dimensional system, and measure how the eigenstructure of $`\mathcal P_\ell`$ and the evolving activation pattern determine the relative efficiency of earlier versus later layers. The observed backwards movement of a contraction threshold should be distinguished from genuine migration of the learning density.

