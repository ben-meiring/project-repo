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
V=\mathrm{Tr}\Sigma,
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
&=\frac12\mathrm{Tr}(\Sigma^{-1}\partial_\ell\Sigma)\\
&=\frac12\mathrm{Tr}(\Sigma^{-1}U_\ell\Sigma+U_\ell^T)\\
&=\mathrm{Tr}U_\ell.
\end{aligned}
```

Therefore,

```math
\boxed{\partial_\ell\log\mathcal A=\mathrm{Tr}U_\ell.}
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
\partial_\tau\partial_\ell\log\mathcal A=\mathrm{Tr}\dot U_\ell
=-\mathrm{Tr}C_\ell.
```

The output covariance satisfies

```math
\Sigma_1=M_\ell\Sigma_\ell M_\ell^T.
```

Cyclicity of the trace therefore yields

```math
\mathrm{Tr}C_\ell=\mathrm{Tr}\Sigma_1=V(1,\tau).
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
\partial_\tau\partial_\ell\log\mathcal A&=-\mathrm{Tr}C_\ell,\\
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
(\mathrm{Tr}C_\ell)^2=\langle I,C_\ell\rangle_F^2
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
+\left\|C_\ell-\frac{\mathrm{Tr}C_\ell}{d}I\right\|_F^2.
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
D_\ell=\mathrm{diag}\left[
\mathrm{sech}^2(A_\ell\mu+b_\ell)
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
&=-\mathrm{Tr}\mathcal P_\ell(C_\ell).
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



---

## Research notes — 30 November 2026

### 1. Exact learning dynamics of a directly parameterized DLRN

We specialize to a single-class regression problem with a common target at the origin. The purpose is to isolate the contraction of an activation-space region from the more complicated problem of separating classes.

Let the forward equation be

```math
\boxed{\partial_\ell h_i=U_\ell(\tau)h_i,}
```

where $`U_\ell\in\mathbb R^{d\times d}`$ is an independently trainable matrix at each depth. In the discrete network with $`L`$ residual blocks, the corresponding update is

```math
h_i^{(k+1)}=\left(I_d+\frac{U_k}{L}\right)h_i^{(k)}.
```

Thus $`U_\ell`$ is both the trainable weight matrix and the local velocity gradient in activation space:

```math
f_\ell(h)=U_\ell h,\qquad D_h f_\ell=U_\ell.
```

The distinction from the factorized model is important: here gradient flow acts directly on $`U_\ell`$, not on two matrices whose product defines $`U_\ell`$. We use the continuous-depth Euclidean gradient-flow convention of the preceding notes, without explicit regularization or weight sharing.

Assume centered inputs $`\langle x_i\rangle_i=0`$. The loss and covariance are

```math
\mathcal L(\tau)=\frac12\langle\|h_i(1,\tau)\|^2\rangle_i,
\qquad
\Sigma_\ell=\langle h_i(\ell,\tau)h_i(\ell,\tau)^T\rangle_i.
```

Define $`V(\ell,\tau)=\mathrm{Tr}\,\Sigma_\ell`$, so $`2\mathcal L=V(1,\tau)`$.

#### 1.1 Hamiltonian and gradient flow

The Hamiltonian is

```math
\mathcal H_i=p_i^T U_\ell h_i.
```

As in the preceding notes, the forward, adjoint and gradient-flow equations are

```math
\boxed{
\begin{aligned}
\partial_\ell h_i&=U_\ell h_i,\\
\partial_\ell p_i&=-U_\ell^T p_i,\\
\partial_\tau U_\ell&=\langle p_i h_i^T\rangle_i.
\end{aligned}
}
```

The boundary conditions are

```math
h_i(0,\tau)=x_i,\qquad p_i(1,\tau)=-h_i(1,\tau).
```

Define the downstream propagator

```math
M_\ell=\frac{\partial h_i(1,\tau)}{\partial h_i(\ell,\tau)}.
```

Because the forward dynamics are linear, the propagator is independent of the sample. In particular,

```math
h_i(1)=M_\ell h_i(\ell),\qquad
p_i(\ell)=-M_\ell^T h_i(1).
```

Substitution into gradient flow gives

```math
\boxed{\partial_\tau U_\ell=-M_\ell^TM_\ell\Sigma_\ell.}
```

This equation holds for arbitrary initialization, including noncommuting matrices at different depths.

### 2. The material-volume learning law (arbitrary initialization)

The area we want to study here is not necessarily the area of a covariance ellipse. We can draw an arbitrary ball around a patch of activation space at a chosen depth and transport the entire ball forwards or backwards through the network.

#### 2.1 A conserved canonical pairing

Consider $`p_i^T h_i`$ at fixed training time. Using the forward and adjoint equations,

```math
\begin{aligned}
\partial_\ell(p_i^T h_i)
&=(\partial_\ell p_i)^Th_i+p_i^T\partial_\ell h_i\\
&=-p_i^TU_\ell h_i+p_i^TU_\ell h_i\\
&=0.
\end{aligned}
```

The pairing is conserved along depth for every sample, and its value is determined by the output boundary condition:

```math
\boxed{p_i(\ell)^T h_i(\ell)=-\|h_i(1)\|^2.}
```

Taking the trace of the gradient-flow equation now gives

```math
\begin{aligned}
\partial_\tau\mathrm{Tr}\,U_\ell
&=\langle\mathrm{Tr}(p_i h_i^T)\rangle_i\\
&=\langle p_i^T h_i\rangle_i\\
&=-\langle\|h_i(1)\|^2\rangle_i.
\end{aligned}
```

Hence

```math
\boxed{\partial_\tau\mathrm{Tr}\,U_\ell=-2\mathcal L(\tau).}
```

The right-hand side is independent of depth. No solution for the weights, small-initialization expansion or simultaneous diagonalization was needed.

An equivalent matrix argument is instructive. Since $`\Sigma_1=M_\ell\Sigma_\ell M_\ell^T`$ and the continuous-depth propagator is invertible,

```math
\dot U_\ell=-M_\ell^T\Sigma_1 M_\ell^{-T}.
```

The update matrices are therefore similar to $`-\Sigma_1`$. Their eigenvalues are identical at every depth, although their eigenvectors and Frobenius norms need not be.

#### 2.2 Transport of an arbitrary ball

Fix a depth $`\ell_0`$ and a region $`\Omega_{\ell_0}`$ of positive finite volume in activation space. For each training time, transport this region to depth $`\ell`$ by the forward or inverse network flow, and denote its volume by $`\mathcal V(\ell,\tau)`$.

Over an infinitesimal forward depth interval,

```math
h(\ell+d\ell)=(I_d+U_\ell\,d\ell)h(\ell)+o(d\ell).
```

Every point undergoes the same linear transformation. Consequently,

```math
\frac{\mathcal V(\ell+d\ell,\tau)}{\mathcal V(\ell,\tau)}
=1+\mathrm{Tr}\,U_\ell\,d\ell+o(d\ell).
```

Thus

```math
\boxed{\partial_\ell\log\mathcal V=\mathrm{Tr}\,U_\ell.}
```

Equivalently, if $`J_{\ell,\ell_0}`$ is the propagator between the two depths, then

```math
\mathcal V(\ell,\tau)
=\mathcal V(\ell_0,\tau)\det J_{\ell,\ell_0}(\tau),
\qquad
\det J_{\ell,\ell_0}
=\exp\left(\int_{\ell_0}^{\ell}\mathrm{Tr}\,U_u\,du\right).
```

The determinant is positive for a continuous linear flow. This calculation is exact for a finite ball, not merely an infinitesimal one: the velocity gradient is constant in activation space at fixed depth and training time.

#### 2.3 Combine the geometric and learning equations

Combining the two preceding boxed equations gives the central result,

```math
\boxed{
\partial_\tau\partial_\ell\log\mathcal V(\ell,\tau)
=-2\mathcal L(\tau).
}
```

Define the accumulated contraction

```math
Q(\tau)=2\int_0^\tau\mathcal L(s)\,ds
=\int_0^\tau V(1,s)\,ds.
```

Then

```math
\boxed{\mathrm{Tr}\,U_\ell(\tau)
=\mathrm{Tr}\,U_\ell(0)-Q(\tau).}
```

Every layer strengthens its local logarithmic volume contraction at exactly the same rate, even if its initial contraction rate differs from that of its neighbors.

Keeping the volume of the reference region at $`\ell_0`$ fixed during training, integration gives

```math
\boxed{
\frac{\mathcal V(\ell,\tau)}{\mathcal V(\ell,0)}
=\exp[-(\ell-\ell_0)Q(\tau)].
}
```

Two choices of reference depth are particularly useful:

- A fixed ball drawn at the input, $`\ell_0=0`$, contracts during training:

```math
\frac{\mathcal V(\ell,\tau)}{\mathcal V(\ell,0)}
=\exp[-\ell Q(\tau)].
```

- A fixed ball drawn around the target at the output, $`\ell_0=1`$, expands when propagated backwards:

```math
\boxed{
\frac{\mathcal V(\ell,\tau)}{\mathcal V(\ell,0)}
=\exp[(1-\ell)Q(\tau)].
}
```

In either case the entire relative volume profile is determined by the boundary loss history, regardless of the shape, location or size of the reference region and regardless of the initial weight matrices. The absolute profile also depends on its initial value.

#### 2.4 Connection to the covariance volume

The covariance ellipse studied in the previous notes is one example of a material region. For full-rank input covariance,

```math
\mathcal A(\ell,\tau)=\sqrt{\det\Sigma_\ell},
\qquad
\partial_\ell\Sigma_\ell=U_\ell\Sigma_\ell+\Sigma_\ell U_\ell^T.
```

Jacobi's identity gives

```math
\partial_\ell\log\mathcal A
=\frac12\mathrm{Tr}(\Sigma_\ell^{-1}\partial_\ell\Sigma_\ell)
=\mathrm{Tr}\,U_\ell.
```

Since the input covariance is fixed, the same learning law applies:

```math
\boxed{
\frac{\mathcal A(\ell,\tau)}{\mathcal A(\ell,0)}
=\left[
\frac{\mathcal A(1,\tau)}{\mathcal A(1,0)}
\right]^\ell
=\exp[-\ell Q(\tau)].
}
```

In two dimensions $`\mathcal A`$ is proportional to the area of the covariance ellipse; in arbitrary dimensions it is proportional to its volume. Full rank is needed for the logarithm of this covariance observable, but not for the material-volume law of a full-dimensional ball.

### 3. Exact matrix solution at identity initialization

The preceding volume law does not determine the boundary loss itself. We can also solve for the loss, the weights and the entire activation profile at identity initialization.

Initially,

```math
U_\ell(0)=0,\qquad M_\ell(0)=I_d,\qquad
\Sigma_\ell(0)=\Sigma_0.
```

Therefore every layer receives the same initial update,

```math
\dot U_\ell(0)=-\Sigma_0.
```

#### 3.1 Constructing an invariant family

Consider the family in which all $`U_\ell=U(\tau)`$ are depth-independent, symmetric and commute with the input covariance. We are not imposing weight sharing or requiring a diagonal architecture: we will show that this family is preserved by the original equations and contains the initial condition.

At fixed training time, the forward and downstream propagators in this family are

```math
h_i(\ell)=e^{\ell U}x_i,\qquad
M_\ell=e^{(1-\ell)U},
```

and symmetry gives

```math
\Sigma_\ell=e^{\ell U}\Sigma_0e^{\ell U}.
```

Substitution into the exact gradient-flow equation gives

```math
\begin{aligned}
\dot U_\ell
&=-e^{2(1-\ell)U}e^{\ell U}\Sigma_0e^{\ell U}\\
&=-\Sigma_0e^{2U}.
\end{aligned}
```

The depth dependence cancels. Moreover, the right-hand side is symmetric and commutes with $`\Sigma_0`$ and $`U`$. Thus the vector field is tangent to this family; by uniqueness of the regular gradient-flow solution, identity-initialized weights remain in it.

Only the symmetric input covariance needs to be diagonalizable. In its orthonormal eigenbasis the weight matrices remain diagonal dynamically, and in a generic coordinate basis they need not be diagonal.

#### 3.2 Integrating the matrix equation

We have reduced the problem to

```math
\dot U=-\Sigma_0e^{2U}.
```

Since $`U`$ and $`\dot U`$ commute,

```math
\partial_\tau e^{-2U}=-2e^{-2U}\dot U=2\Sigma_0.
```

Integrating from the identity-initialized network,

```math
e^{-2U}=I_d+2\tau\Sigma_0.
```

Taking the matrix logarithm yields

```math
\boxed{U_\ell(\tau)=-\frac12\log(I_d+2\tau\Sigma_0).}
```

The entire weight evolution is determined by the input covariance. No isotropy assumption is required, and the result holds in arbitrary activation dimension.

For finite training times this is also the limit of small nonzero direct-matrix initialization, by continuous dependence on the initial conditions. This statement concerns the directly parameterized DLRN; setting both factors of a factorized residual branch to zero would instead eliminate their learning gradients.

#### 3.3 Extension to commuting nonzero initialization

If all initial matrices $`U_\ell(0)`$ are symmetric and mutually commuting with each other and $`\Sigma_0`$, the same argument works even when they vary with depth. Writing

```math
\Sigma_1(0)=
\Sigma_0\exp\left(2\int_0^1 U_u(0)\,du\right),
```

the exact solution is

```math
\boxed{
U_\ell(\tau)=U_\ell(0)-\frac12\log(I_d+2\tau\Sigma_1(0)).
}
```

The additive change is uniform through depth, rather than the weights themselves necessarily being equal. For arbitrary noncommuting initialization this explicit matrix solution is not available from the same argument, but the material-volume law in Section 2 remains exact.

### 4. Predicting the internal geometry from the data

For identity initialization the forward solution is

```math
\boxed{
h_i(\ell,\tau)=(I_d+2\tau\Sigma_0)^{-\ell/2}x_i.
}
```

Consequently,

```math
\boxed{
\Sigma(\ell,\tau)=\Sigma_0(I_d+2\tau\Sigma_0)^{-\ell}.
}
```

Let $`\lambda_a`$ be the eigenvalues of $`\Sigma_0`$. The predicted variance and boundary loss are

```math
\boxed{
\begin{aligned}
V(\ell,\tau)&=\sum_{a=1}^d\lambda_a(1+2\tau\lambda_a)^{-\ell},\\
\mathcal L(\tau)&=\frac12\sum_{a=1}^d\frac{\lambda_a}{1+2\tau\lambda_a}.
\end{aligned}
}
```

The integrated loss has a particularly simple form:

```math
Q(\tau)=\frac12\sum_{a=1}^d\log(1+2\tau\lambda_a).
```

Substituting this into the general material-volume law gives a prediction using only the input covariance eigenvalues. For a fixed region transported from the input,

```math
\boxed{
\frac{\mathcal V(\ell,\tau)}{\mathcal V(0)}
=\prod_{a=1}^d(1+2\tau\lambda_a)^{-\ell/2}.
}
```

For a fixed ball at the output propagated backwards,

```math
\boxed{
\frac{\mathcal V(\ell,\tau)}{\mathcal V(1)}
=\prod_{a=1}^d(1+2\tau\lambda_a)^{(1-\ell)/2}.
}
```

For full-rank covariance, the late-time scalings are therefore

```math
\mathcal L(\tau)\sim\frac{d}{4\tau},\qquad
\mathcal V_{\rm forward}(\ell,\tau)\propto\tau^{-d\ell/2},
\qquad
\mathcal V_{\rm backward}(\ell,\tau)\propto\tau^{d(1-\ell)/2}.
```

These results determine volumes without requiring that the transported ball remain spherical. The individual semiaxes are rescaled by the corresponding factors $`(1+2\tau\lambda_a)^{-\ell/2}`$ in forward propagation from the input, or $`(1+2\tau\lambda_a)^{(1-\ell)/2}`$ in backward propagation from the output.

For completeness, the participation-ratio effective dimension of the activation covariance is

```math
d_{\rm eff}(\ell,\tau)
=
\frac{\left[\sum_a\lambda_a(1+2\tau\lambda_a)^{-\ell}\right]^2}
{\sum_a\lambda_a^2(1+2\tau\lambda_a)^{-2\ell}}.
```

This is a measure of anisotropy, not the Hausdorff dimension of a transported region. Finite-time continuous linear propagation is invertible.

### 5. Interpretation: an apparent backward-moving contraction front

At identity initialization, each eigenmode has a local fractional contraction rate independent of depth,

```math
u_a(\tau)=-\frac12\log(1+2\tau\lambda_a).
```

Nevertheless, the magnitude of its depth velocity is proportional to the current activation magnitude,

```math
|\partial_\ell h_{i,a}|=|u_a|\,e^{\ell u_a}|x_{i,a}|.
```

Earlier layers act on larger fluctuations, whereas later layers act on fluctuations that have already contracted. As training strengthens the contraction rate uniformly, the depth required to reach a prescribed contraction threshold moves towards the input. This gives the appearance of a propagating contraction front without requiring migration of weight updates or exhaustion of the upper layers.

For example, define a volume front by requiring a contraction by a factor $`q>1`$ relative to the initialized volume at that depth. The arbitrary-initialization law gives

```math
\frac{\mathcal V(\ell_*,\tau)}{\mathcal V(\ell_*,0)}
=\frac1q
\quad\Longrightarrow\quad
\boxed{\ell_*=\frac{\log q}{Q(\tau)}.}
```

This applies after the threshold has first been reached somewhere in the network. A radius front based on RMS variance instead satisfies

```math
V(\ell_*,\tau)=\epsilon^2 V(0).
```

For identity initialization and an unrestricted matrix network the latter is predicted by the eigenvalue sum in Section 4, not by identifying variance and volume.

### 6. Connection to the accumulated work

Recall the previous day's exact gradient-flow work identity,

```math
\partial_\tau\partial_\ell W
=\|\dot U_\ell\|_F^2,\qquad
W(1,\tau)=\mathcal L(0)-\mathcal L(\tau).
```

The material-volume law can therefore also be written as

```math
\boxed{
\partial_\tau\partial_\ell\log\mathcal V
=-2[\mathcal L(0)-W(1,\tau)].
}
```

Differentiating once more in training time,

```math
\boxed{
\partial_\tau^2\partial_\ell\log\mathcal V
=2\partial_\tau W(1,\tau).
}
```

The local trace and norm relation yields

```math
\boxed{
\partial_\tau\partial_\ell W
\geq \frac1d
\left(\partial_\tau\partial_\ell\log\mathcal V\right)^2.
}
```

One can integrate this bound while retaining the full time dependence of the work rate. For a fixed reference region at the input,

```math
\left|\log\frac{\mathcal V(\ell,\tau)}{\mathcal V(\ell,0)}\right|
\leq
\sqrt{d\ell}\int_0^\tau
\sqrt{\partial_s W(\ell,s)}\,ds.
```

In the scalar directly parameterized DLRN the spatial Cauchy–Schwarz inequality is saturated, since $`\dot U_\ell=-V(1,\tau)`$ is uniform across depth and has fixed sign. Applying another Cauchy–Schwarz inequality over time would give the older, weaker bound proportional to $`\sqrt{\tau W}`$ and discard the slowdown of the learning dynamics.

The material-volume law itself is stronger: it is an equality, valid at arbitrary initialization without an inequality or an explicit solution of the matrix equations.

All continuum equalities above use independently trainable direct matrices, common zero targets, a linear velocity field and Euclidean gradient flow. At finite residual depth, the exact volume multiplier of a block is $`|\det(I_d+U_k/L)|`$; the continuum law uses its infinitesimal limit rather than treating a discrete GD step or Adam as exact gradient flow.


---

### 7. Weight decay in the directly parameterized DLRN

We now include an explicit L2 weight penalty in the continuous-depth, directly parameterized linear residual network. This is a separate extension of the unregularized learning laws above, not a regularizer imposed in the original experiments.

For now take centered inputs, a single common target at the origin, and the linear velocity field $`f_\ell(h)=U_\ell h`$. The training objective becomes

```math
\mathcal J(\tau)=\mathcal L(\tau)+\frac{\gamma}{2}\int_0^1 d\ell\,\|U_\ell(\tau)\|_F^2,\qquad \gamma>0.
```

Here $`\mathcal L=\frac12\mathrm{Tr}\,\Sigma_1`$ is the endpoint MSE, excluding the regularizer. The forward and adjoint equations are unchanged, and the independently parameterized layers evolve by Euclidean gradient flow:

```math
\boxed{
\partial_\tau U_\ell
=-M_\ell^TM_\ell\Sigma_\ell-\gamma U_\ell.
}
```

Weight decay drives the residual velocity gradient towards zero, i.e. towards identity propagation, opposing the contraction driven by endpoint supervision.

#### 7.1 The modified material-volume law

The material-volume identity is purely kinematic and is unaffected by the optimizer:

```math
\partial_\ell\log\mathcal V=\mathrm{Tr}\,U_\ell.
```

As before, $`M_\ell\Sigma_\ell M_\ell^T=\Sigma_1`$. Taking the trace of the learning equation gives

```math
\partial_\tau\mathrm{Tr}\,U_\ell
=-\mathrm{Tr}\,\Sigma_1-\gamma\mathrm{Tr}\,U_\ell
=-2\mathcal L-\gamma\mathrm{Tr}\,U_\ell.
```

Consequently,

```math
\boxed{
(\partial_\tau+\gamma)\partial_\ell\log\mathcal V
=-2\mathcal L(\tau).
}
```

This equation is exact for arbitrary initial linear weight matrices under the stated zero-target assumptions. Its solution is

```math
\mathrm{Tr}\,U_\ell(\tau)=e^{-\gamma\tau}\mathrm{Tr}\,U_\ell(0)-Q_\gamma(\tau),
```

where

```math
Q_\gamma(\tau)=2\int_0^\tau ds\,e^{-\gamma(\tau-s)}\mathcal L(s),
\qquad
\dot Q_\gamma=2\mathcal L-\gamma Q_\gamma,
\qquad Q_\gamma(0)=0.
```

Weight decay exponentially forgets the initial contraction profile and gives the loss history a finite memory timescale $`1/\gamma`$. The unregularized accumulated contraction is recovered at fixed training time as $`\gamma\to0`$.

For a region anchored at a fixed depth $`\ell_0`$, with fixed reference volume, integration over depth gives the general profile

```math
\boxed{
\log\frac{\mathcal V(\ell,\tau)}{\mathcal V(\ell_0)}
=e^{-\gamma\tau}\log\frac{\mathcal V(\ell,0)}{\mathcal V(\ell_0)}
-(\ell-\ell_0)Q_\gamma(\tau).
}
```

At identity initialization the first term vanishes, so forward and backward profiles are respectively

```math
\boxed{
\frac{\mathcal V(\ell,\tau)}{\mathcal V(0)}
=e^{-\ell Q_\gamma(\tau)},
\qquad
\frac{\mathcal V(\ell,\tau)}{\mathcal V(1)}
=e^{(1-\ell)Q_\gamma(\tau)}.
}
```

The second expression describes the inverse image of a fixed ball around the output target. The depth profile is still exponential, but its rate of contraction or expansion need not grow indefinitely.

#### 7.2 Exact reduction at identity initialization

The invariant family constructed in Section 3 survives the addition of the term $`-\gamma U_\ell`$: all layers remain equal, symmetric and commute with the input covariance. This follows dynamically from the initial condition, rather than from weight sharing.

```math
\boxed{
\dot U=-\Sigma_0e^{2U}-\gamma U.
}
```

In the orthonormal eigenbasis $`\Sigma_0=R\,\mathrm{diag}(\lambda_a)R^T`$, the eigenvalues of $`U=R\,\mathrm{diag}(u_a)R^T`$ evolve independently:

```math
\boxed{
\dot u_a=-\lambda_a e^{2u_a}-\gamma u_a,\qquad u_a(0)=0.
}
```

The solution at finite training time can be obtained by one-dimensional integration of each mode. Equivalently, for $`q_a=-2u_a`$,

```math
\dot q_a=2\lambda_a e^{-q_a}-\gamma q_a,
\qquad
\tau=\int_0^{q_a(\tau)}\frac{dz}{2\lambda_a e^{-z}-\gamma z}
\quad(\lambda_a>0).
```

The activations and covariance at any depth are then

```math
h_i(\ell,\tau)=R\,\mathrm{diag}(e^{\ell u_a(\tau)})R^Tx_i,
\qquad
\Sigma_\ell=R\,\mathrm{diag}(\lambda_a e^{2\ell u_a(\tau)})R^T.
```

#### 7.3 Exact late-time solution

For $`\gamma>0`$ the scalar vector field has a unique stable zero: its derivative with respect to $`u_a`$ is $`-2\lambda_a e^{2u_a}-\gamma<0`$. Starting at identity, each nonzero-variance mode contracts monotonically towards this zero.

At equilibrium,

```math
0=-\lambda_a e^{2u_a^*}-\gamma u_a^*.
```

Setting $`q_a^*=-2u_a^*`$ gives

```math
q_a^* e^{q_a^*}=\frac{2\lambda_a}{\gamma}.
```

Using the principal Lambert W function, denoted $`\mathsf W_0`$ to distinguish it from our accumulated canonical work $`W`$, we obtain

```math
\boxed{
u_a^*=-\frac12\mathsf W_0\left(\frac{2\lambda_a}{\gamma}\right).
}
```

Thus the limiting matrix and the limiting unregularized endpoint loss are

```math
\boxed{
U^*=-\frac12 R\,\mathrm{diag}\left(\mathsf W_0\left(\frac{2\lambda_a}{\gamma}\right)\right)R^T,
\qquad
\mathcal L_*=\frac{\gamma}{4}\sum_a\mathsf W_0\left(\frac{2\lambda_a}{\gamma}\right).
}
```

The expression for $`\mathcal L_*`$ follows directly from $`\lambda_a e^{2u_a^*}=-\gamma u_a^*`$. The local logarithmic contraction rate at equilibrium is

```math
\boxed{
\mathrm{Tr}\,U^*=-\frac{2\mathcal L_*}{\gamma},
\qquad
Q_\gamma^*=\frac{2\mathcal L_*}{\gamma}.
}
```

Linearizing the mode equation around equilibrium gives

```math
\partial_\tau\delta u_a
=-\gamma(1+q_a^*)\delta u_a+O(\delta u_a^2),
```

so nonzero-variance modes approach equilibrium exponentially, with mode-dependent relaxation rates. Zero-variance modes remain zero at identity initialization.

The exact forward and backward material-volume profiles at late training time are

```math
\boxed{
\frac{\mathcal V(\ell,\infty)}{\mathcal V(0)}
=\exp\left[-\frac{\ell}{2}\sum_a\mathsf W_0\left(\frac{2\lambda_a}{\gamma}\right)\right]
=\exp\left[-\frac{2\mathcal L_*}{\gamma}\ell\right],
}
```

```math
\boxed{
\frac{\mathcal V(\ell,\infty)}{\mathcal V(1)}
=\exp\left[\frac{1-\ell}{2}\sum_a\mathsf W_0\left(\frac{2\lambda_a}{\gamma}\right)\right]
=\exp\left[\frac{2\mathcal L_*}{\gamma}(1-\ell)\right].
}
```

The inverse image of a circular output loop is generally an ellipse. Its principal semiaxes are rescaled by $`\exp[(1-\ell)q_a^*/2]`$. Both the shape and volume can be predicted from the input covariance and weight decay alone, in this special centered, identity-initialized model.

For a volume contraction threshold $`q>1`$ relative to the initialized volume at the same depth, the front saturates at

```math
\ell_*^\infty=\frac{\log q}{Q_\gamma^*}=\frac{\gamma\log q}{2\mathcal L_*},
```

provided $`0<Q_\gamma^*`$ and the threshold is attained within the network ($`\ell_*^\infty\leq1`$).

#### 7.4 Interpretation of the late-time limit

Without weight decay, our previous solution was $`u_a=-\frac12\log(1+2\lambda_a\tau)`$. The loss goes to zero but the nonzero-variance weight eigenvalues diverge logarithmically. The volume of the transported region tends to zero at any positive depth in forward propagation, and the inverse volume grows without bound at depths below the output.

With positive weight decay, the loss generally remains nonzero and the weights and geometry converge to finite values. The supervision and weight decay balance at late times. In the weak-decay limit $`\gamma\to0^+`$, $`\mathcal L_*\to0`$ while $`Q_\gamma^*\to\infty`$ if any covariance eigenvalue is positive. This follows from the large-argument asymptotics of the Lambert W function.

| Observable (identity-initialized centered DLRN) | No weight decay | Positive weight decay |
|---|---|---|
| Weights in nonzero-variance directions | Diverge logarithmically | Converge to finite values |
| Endpoint MSE | Tends to zero | Finite positive residual loss for nontrivial data |
| Local logarithmic contraction | Strengthens indefinitely | Saturates at $`-2\mathcal L_*/\gamma`$ |
| Backward volume expansion | Unbounded | Finite |
| Volume contraction front | Moves towards the input | Saturates, if reached |

These exact late-time expressions require the centered identity-initialized direct linear model. They are not an analytic solution of the factorized tanh network or of the general affine model.

For clarity, in the presence of weight decay, the original boundary work identity still holds, $`W(1,\tau)=\mathcal L(0)-\mathcal L(\tau)`$, but the original positive local work density is modified:

```math
\partial_\ell\partial_\tau W
=\|\dot U_\ell\|_F^2+\frac{\gamma}{2}\partial_\tau\|U_\ell\|_F^2.
```

It is the regularized objective $`\mathcal J`$, rather than necessarily the endpoint loss alone, that is monotonically decreasing under the regularized gradient flow.

### 8. Extension to a common nonzero target and centroid transport

The assumptions of the centered solution should be distinguished from the general volume formalism. The identity $`\partial_\ell\log\mathcal V=\mathrm{Tr}\,U_\ell`$ remains exact for any affine velocity field. The canonical work and adjoint identities derived earlier are not restricted to targets at the origin.

For a purely linear network with arbitrary targets, the conserved pairing $`p_i^Th_i`$ implies

```math
\boxed{
(\partial_\tau+\gamma)\partial_\ell\log\mathcal V
=\left\langle(T_i-h_i(1))^Th_i(1)\right\rangle_i
=-2\mathcal L+\left\langle T_i^T(T_i-h_i(1))\right\rangle_i.
}
```

For centered inputs and a purely linear network with a common target $`T`$, the output centroid is identically zero, so the learning dynamics of the weights are identical to those for target zero. However, the total loss now includes the irreducible constant $`\|T\|^2/2`$, and the source in the volume law is minus the output covariance trace, not minus twice the total loss.

To describe translation as well as contraction we should study the directly parameterized affine DLRN

```math
f_\ell(h)=U_\ell h+c_\ell.
```

For one class with common target $`T`$, decompose the activations into their centroid $`\mu_\ell`$ and centered fluctuations $`\xi_i=h_i-\mu_\ell`$, with covariance $`\Sigma_\ell=\langle\xi_i\xi_i^T\rangle`$. The loss decomposes exactly as

```math
\mathcal L=\frac12\|\mu_1-T\|^2+\frac12\mathrm{Tr}\,\Sigma_1.
```

The average adjoint is $`\bar p_\ell=M_\ell^T(T-\mu_1)`$, where $`M_\ell`$ is the downstream linear sensitivity. The forward and adjoint equations in depth are

```math
\begin{aligned}
\partial_\ell\mu_\ell&=U_\ell\mu_\ell+c_\ell,\\
\partial_\ell\Sigma_\ell&=U_\ell\Sigma_\ell+\Sigma_\ell U_\ell^T,\\
\partial_\ell M_\ell&=-M_\ell U_\ell,\\
\partial_\ell\bar p_\ell&=-U_\ell^T\bar p_\ell,
\end{aligned}
```

with boundary conditions $`\mu_0=\langle x_i\rangle`$, $`\Sigma_0=\mathrm{Cov}(x_i)`$, $`M_1=I`$, and $`\bar p_1=T-\mu_1`$.

Taking the same L2 penalty on both direct parameters, $`\gamma(\|U_\ell\|_F^2+\|c_\ell\|^2)/2`$ integrated over depth, the exact training equations are

```math
\boxed{
\begin{aligned}
\partial_\tau U_\ell&=-M_\ell^TM_\ell\Sigma_\ell+\bar p_\ell\mu_\ell^T-\gamma U_\ell,\\
\partial_\tau c_\ell&=\bar p_\ell-\gamma c_\ell.
\end{aligned}
}
```

This gives the generalized volume learning law

```math
\boxed{
(\partial_\tau+\gamma)\partial_\ell\log\mathcal V
=-\mathrm{Tr}\,\Sigma_1+\bar p_\ell^T\mu_\ell.
}
```

The first term is depth-independent and drives contraction. The second term couples centroid transport to contraction and can have either sign. If $`\mu_1=T`$, the mean adjoint vanishes, and the centered volume law holds instantaneously, regardless of the location of the target. It also provides a natural effective description of learning when the centroid term is negligible compared to the output covariance trace. Exact centroid matching need not persist under ordinary joint gradient flow.

#### 8.1 Centroid transport generates curvature of the log-volume profile

Differentiate the centroid pairing in depth:

```math
\partial_\ell(\bar p_\ell^T\mu_\ell)
=-\bar p_\ell^TU_\ell\mu_\ell+\bar p_\ell^T(U_\ell\mu_\ell+c_\ell)
=\bar p_\ell^Tc_\ell.
```

Thus, defining $`K_\ell=\partial_\ell^2\log\mathcal V=\partial_\ell\mathrm{Tr}\,U_\ell`$,

```math
(\partial_\tau+\gamma)K_\ell
=\bar p_\ell^Tc_\ell
=\frac12\partial_\tau\|c_\ell\|^2+\gamma\|c_\ell\|^2.
```

For identity initialization ($`U_\ell(0)=0,\ c_\ell(0)=0`$) and **no weight decay**, integration gives the particularly simple exact identity

```math
\boxed{
\partial_\ell^2\log\mathcal V=\frac12\|c_\ell\|^2.
}
```

With the same identity initialization and positive L2 decay on both parameters, the corresponding solution is

```math
\boxed{
K_\ell(\tau)=\frac12\|c_\ell(\tau)\|^2+
\frac{\gamma}{2}\int_0^\tau ds\,e^{-\gamma(\tau-s)}\|c_\ell(s)\|^2.
}
```

At any stationary point with positive decay, $`K_\ell^*=\|c_\ell^*\|^2`$. The curvature is therefore nonnegative in either identity-initialized case. The local logarithmic contraction rate increases with depth; where it is negative, contraction is stronger in earlier layers than later layers. In particular, a nonlinear depth profile of the logarithmic volume can arise even in an affine network, without nonlinear activation functions. This is a potential contribution to the nonuniform contraction observed in the DNLRN, rather than an established explanation of those experiments.

The affine system can equivalently be written as a linear system in homogeneous coordinates:

```math
\widetilde h=\begin{pmatrix}h\\1\end{pmatrix},
\qquad
\widetilde U_\ell=\begin{pmatrix}U_\ell&c_\ell\\0&0\end{pmatrix},
\qquad
\partial_\ell\widetilde h=\widetilde U_\ell\widetilde h.
```

The last row must remain zero, so the extra coordinate stays fixed at one. This is a constrained linear parameterization, not the unrestricted higher-dimensional linear problem solved in Section 3.

#### 8.2 Equilibrium equations for the affine system with weight decay

For $`\gamma>0`$ at a stationary point, write $`G_\ell=\langle p_i h_i^T\rangle_i`$. Then $`G_\ell=\gamma U_\ell`$ and $`\bar p_\ell=\gamma c_\ell`$. The forward and adjoint equations imply

```math
\partial_\ell G_\ell=-U_\ell^TG_\ell+G_\ell U_\ell^T+\bar p_\ell c_\ell^T.
```

To see the reduction explicitly, differentiate the first stationarity condition and use the forward and adjoint equations:

```math
\begin{aligned}
\gamma\partial_\ell U_\ell
&=\left\langle
(\partial_\ell p_i)h_i^T+p_i(\partial_\ell h_i)^T
\right\rangle_i\\
&=\left\langle
-U_\ell^Tp_i h_i^T+p_i(U_\ell h_i+c_\ell)^T
\right\rangle_i\\
&=-U_\ell^T\langle p_i h_i^T\rangle_i
+\langle p_i h_i^T\rangle_i U_\ell^T
+\langle p_i\rangle_i c_\ell^T\\
&=-\gamma U_\ell^TU_\ell+\gamma U_\ell U_\ell^T
+\gamma c_\ell c_\ell^T.
\end{aligned}
```

Similarly, differentiating the second stationarity condition gives

```math
\begin{aligned}
\gamma\partial_\ell c_\ell
&=\langle\partial_\ell p_i\rangle_i\\
&=-U_\ell^T\langle p_i\rangle_i\\
&=-\gamma U_\ell^Tc_\ell.
\end{aligned}
```

Dividing by the positive, depth-independent weight-decay coefficient #### 8.2 Equilibrium equations for the affine system with weight decay

For $`\gamma>0`$ at a stationary point, write $`G_\ell=\langle p_i h_i^T\rangle_i`$. Then $`G_\ell=\gamma U_\ell`$ and $`\bar p_\ell=\gamma c_\ell`$. The forward and adjoint equations imply

```math
\partial_\ell G_\ell=-U_\ell^TG_\ell+G_\ell U_\ell^T+\bar p_\ell c_\ell^T.
```

\gamma`$ gives

```math
\boxed{
\begin{aligned}
\partial_\ell U_\ell&=[U_\ell,U_\ell^T]+c_\ell c_\ell^T,\\
\partial_\ell c_\ell&=-U_\ell^Tc_\ell.
\end{aligned}
}
```

Taking the trace of the first equilibrium equation eliminates the commutator exactly:

```math
\begin{aligned}
\partial_\ell\mathrm{Tr}\,U_\ell
&=\mathrm{Tr}(U_\ell U_\ell^T-U_\ell^TU_\ell)
+\mathrm{Tr}(c_\ell c_\ell^T)\\
&=\|c_\ell\|^2.
\end{aligned}
```

Using the material-volume identity #### 8.2 Equilibrium equations for the affine system with weight decay

For $`\gamma>0`$ at a stationary point, write $`G_\ell=\langle p_i h_i^T\rangle_i`$. Then $`G_\ell=\gamma U_\ell`$ and $`\bar p_\ell=\gamma c_\ell`$. The forward and adjoint equations imply

```math
\partial_\ell G_\ell=-U_\ell^TG_\ell+G_\ell U_\ell^T+\bar p_\ell c_\ell^T.
```

To see the reduction explicitly, differentiate the first stationarity condition and use the forward and adjoint equations:

```math
\begin{aligned}
\gamma\partial_\ell U_\ell
&=\left\langle
(\partial_\ell p_i)h_i^T+p_i(\partial_\ell h_i)^T
\right\rangle_i\\
&=\left\langle
-U_\ell^Tp_i h_i^T+p_i(U_\ell h_i+c_\ell)^T
\right\rangle_i\\
&=-U_\ell^T\langle p_i h_i^T\rangle_i
+\langle p_i h_i^T\rangle_i U_\ell^T
+\langle p_i\rangle_i c_\ell^T\\
&=-\gamma U_\ell^TU_\ell+\gamma U_\ell U_\ell^T
+\gamma c_\ell c_\ell^T.
\end{aligned}
```

Similarly, differentiating the second stationarity condition gives

```math
\begin{aligned}
\gamma\partial_\ell c_\ell
&=\langle\partial_\ell p_i\rangle_i\\
&=-U_\ell^T\langle p_i\rangle_i\\
&=-\gamma U_\ell^Tc_\ell.
\end{aligned}
```

Dividing by the positive, depth-independent weight-decay coefficient #### 8.2 Equilibrium equations for the affine system with weight decay

For $`\gamma>0`$ at a stationary point, write $`G_\ell=\langle p_i h_i^T\rangle_i`$. Then $`G_\ell=\gamma U_\ell`$ and $`\bar p_\ell=\gamma c_\ell`$. The forward and adjoint equations imply

```math
\partial_\ell G_\ell=-U_\ell^TG_\ell+G_\ell U_\ell^T+\bar p_\ell c_\ell^T.
```

\gamma`$ gives

```math
\boxed{
\begin{aligned}
\partial_\ell U_\ell&=[U_\ell,U_\ell^T]+c_\ell c_\ell^T,\\
\partial_\ell c_\ell&=-U_\ell^Tc_\ell.
\end{aligned}
}
```

\partial_\ell\log\mathcal V=\mathrm{Tr}\,U_\ell`$, we recover

```math
\boxed{
\partial_\ell^2\log\mathcal V=\|c_\ell\|^2.
}
```

This is exact in arbitrary activation dimension at any stationary point with the same positive, constant weight decay on both #### 8.2 Equilibrium equations for the affine system with weight decay

For $`\gamma>0`$ at a stationary point, write $`G_\ell=\langle p_i h_i^T\rangle_i`$. Then $`G_\ell=\gamma U_\ell`$ and $`\bar p_\ell=\gamma c_\ell`$. The forward and adjoint equations imply

```math
\partial_\ell G_\ell=-U_\ell^TG_\ell+G_\ell U_\ell^T+\bar p_\ell c_\ell^T.
```

To see the reduction explicitly, differentiate the first stationarity condition and use the forward and adjoint equations:

```math
\begin{aligned}
\gamma\partial_\ell U_\ell
&=\left\langle
(\partial_\ell p_i)h_i^T+p_i(\partial_\ell h_i)^T
\right\rangle_i\\
&=\left\langle
-U_\ell^Tp_i h_i^T+p_i(U_\ell h_i+c_\ell)^T
\right\rangle_i\\
&=-U_\ell^T\langle p_i h_i^T\rangle_i
+\langle p_i h_i^T\rangle_i U_\ell^T
+\langle p_i\rangle_i c_\ell^T\\
&=-\gamma U_\ell^TU_\ell+\gamma U_\ell U_\ell^T
+\gamma c_\ell c_\ell^T.
\end{aligned}
```

Similarly, differentiating the second stationarity condition gives

```math
\begin{aligned}
\gamma\partial_\ell c_\ell
&=\langle\partial_\ell p_i\rangle_i\\
&=-U_\ell^T\langle p_i\rangle_i\\
&=-\gamma U_\ell^Tc_\ell.
\end{aligned}
```

Dividing by the positive, depth-independent weight-decay coefficient #### 8.2 Equilibrium equations for the affine system with weight decay

For $`\gamma>0`$ at a stationary point, write $`G_\ell=\langle p_i h_i^T\rangle_i`$. Then $`G_\ell=\gamma U_\ell`$ and $`\bar p_\ell=\gamma c_\ell`$. The forward and adjoint equations imply

```math
\partial_\ell G_\ell=-U_\ell^TG_\ell+G_\ell U_\ell^T+\bar p_\ell c_\ell^T.
```

\gamma`$ gives

```math
\boxed{
\begin{aligned}
\partial_\ell U_\ell&=[U_\ell,U_\ell^T]+c_\ell c_\ell^T,\\
\partial_\ell c_\ell&=-U_\ell^Tc_\ell.
\end{aligned}
}
```

U_\ell`$ and #### 8.2 Equilibrium equations for the affine system with weight decay

For $`\gamma>0`$ at a stationary point, write $`G_\ell=\langle p_i h_i^T\rangle_i`$. Then $`G_\ell=\gamma U_\ell`$ and $`\bar p_\ell=\gamma c_\ell`$. The forward and adjoint equations imply

```math
\partial_\ell G_\ell=-U_\ell^TG_\ell+G_\ell U_\ell^T+\bar p_\ell c_\ell^T.
```

To see the reduction explicitly, differentiate the first stationarity condition and use the forward and adjoint equations:

```math
\begin{aligned}
\gamma\partial_\ell U_\ell
&=\left\langle
(\partial_\ell p_i)h_i^T+p_i(\partial_\ell h_i)^T
\right\rangle_i\\
&=\left\langle
-U_\ell^Tp_i h_i^T+p_i(U_\ell h_i+c_\ell)^T
\right\rangle_i\\
&=-U_\ell^T\langle p_i h_i^T\rangle_i
+\langle p_i h_i^T\rangle_i U_\ell^T
+\langle p_i\rangle_i c_\ell^T\\
&=-\gamma U_\ell^TU_\ell+\gamma U_\ell U_\ell^T
+\gamma c_\ell c_\ell^T.
\end{aligned}
```

Similarly, differentiating the second stationarity condition gives

```math
\begin{aligned}
\gamma\partial_\ell c_\ell
&=\langle\partial_\ell p_i\rangle_i\\
&=-U_\ell^T\langle p_i\rangle_i\\
&=-\gamma U_\ell^Tc_\ell.
\end{aligned}
```

Dividing by the positive, depth-independent weight-decay coefficient #### 8.2 Equilibrium equations for the affine system with weight decay

For $`\gamma>0`$ at a stationary point, write $`G_\ell=\langle p_i h_i^T\rangle_i`$. Then $`G_\ell=\gamma U_\ell`$ and $`\bar p_\ell=\gamma c_\ell`$. The forward and adjoint equations imply

```math
\partial_\ell G_\ell=-U_\ell^TG_\ell+G_\ell U_\ell^T+\bar p_\ell c_\ell^T.
```

\gamma`$ gives

```math
\boxed{
\begin{aligned}
\partial_\ell U_\ell&=[U_\ell,U_\ell^T]+c_\ell c_\ell^T,\\
\partial_\ell c_\ell&=-U_\ell^Tc_\ell.
\end{aligned}
}
```

c_\ell`$. No centering, diagonalization or commuting-matrix assumption is needed. The curvature refers to depth, not position within activation space; for an affine network the fractional volume change through depth is the same for every material region. The boundary data must still satisfy the endpoint supervision, covariance and stationarity conditions above. These are exact necessary equilibrium equations; convergence and a general explicit solution of the coupled affine system have not yet been established. The zero-target Lambert W solution is our solved reference case.
