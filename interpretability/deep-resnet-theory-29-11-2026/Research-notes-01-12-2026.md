# Research notes — 1 December 2026

## Hamiltonian injection during gradient flow

We want to understand how training shapes the inference-time dynamics of residual networks. In particular, can gradient descent explain why later layers sometimes act as iterative refinements of the prediction?

This investigation is motivated by Jastrzębski et al. (2018), [Residual Connections Encourage Iterative Inference](https://arxiv.org/abs/1710.04773) ([PDF](https://arxiv.org/pdf/1710.04773)), particularly their analysis of layerwise loss reduction in Section 3. The Hamiltonian identities below develop this idea within our continuous-depth gradient-flow formalism.

### 1. General residual networks

Consider a continuous-depth residual network with independently trainable parameter fields and an arbitrary differentiable velocity field:

```math
\partial_\ell h_i=f_\ell(h_i,\theta_\ell),
\qquad
\mathcal L(\tau)=\langle L_i(h_i(1,\tau))\rangle_i.
```

Here $`\ell\in[0,1]`$ denotes depth and $`\tau`$ denotes training time. Define the sample Hamiltonian and its dataset average:

```math
\mathcal H_i=p_i^Tf_\ell(h_i,\theta_\ell),
\qquad
\overline{\mathcal H}_\ell=\langle\mathcal H_i\rangle_i.
```

The canonical equations are

```math
\begin{aligned}
\partial_\ell h_i&=\frac{\partial\mathcal H_i}{\partial p_i}=f_\ell,\\
\partial_\ell p_i&=-\frac{\partial\mathcal H_i}{\partial h_i}=-(D_hf_\ell)^Tp_i,
\end{aligned}
```

with boundary conditions

```math
h_i(0)=x_i,\qquad p_i(1)=-\nabla_h L_i(h_i(1)).
```

Under ordinary Euclidean gradient flow, without weight decay,

```math
\boxed{
\partial_\tau\theta_\ell
=\left\langle(D_\theta f_\ell)^Tp_i\right\rangle_i
=\nabla_{\theta_\ell}\overline{\mathcal H}_\ell\big|_{h,p}.
}
```

Thus gradient descent on the endpoint loss is equivalent to local gradient ascent on the averaged Hamiltonian, when evaluating the parameter derivative with the activations and momenta held fixed.

By the chain rule,

```math
\begin{aligned}
\left.\partial_\tau\overline{\mathcal H}_\ell\right|_{h,p}
&=\left\langle p_i^T(D_\theta f_\ell)\partial_\tau\theta_\ell\right\rangle_i\\
&=\left(\nabla_{\theta_\ell}\overline{\mathcal H}_\ell\big|_{h,p}\right)^T\partial_\tau\theta_\ell\\
&=\|\partial_\tau\theta_\ell\|^2.
\end{aligned}
```

Hence the general Hamiltonian injection law is

```math
\boxed{
\left.\partial_\tau\overline{\mathcal H}_\ell\right|_{h,p}
=\|\partial_\tau\theta_\ell\|^2\geq0.
}
```

This is precisely the local work density derived in the [previous notes](README.md):

```math
\left.\partial_\tau\overline{\mathcal H}_\ell\right|_{h,p}
=\partial_\ell\partial_\tau W.
```

The full training-time derivative also contains the response of the activations and adjoints:

```math
\partial_\tau\overline{\mathcal H}_\ell
=\|\partial_\tau\theta_\ell\|^2
+\left\langle
(\partial_\tau p_i)^Tf_\ell
+p_i^T(D_h f_\ell)\partial_\tau h_i
\right\rangle_i.
```

The first term is nonnegative and represents direct Hamiltonian injection by learning. The remaining terms need not be positive. We have not proved monotonic growth of the Hamiltonian itself.

### 2. Homogeneous parameterizations

Split the local parameters into $`\theta_\ell=(w_\ell,z_\ell)`$. Suppose the velocity field is homogeneous of degree $`k\neq0`$ in the subset $`w_\ell`$:

```math
f_\ell(h;\alpha w_\ell,z_\ell)=\alpha^k f_\ell(h;w_\ell,z_\ell),
\qquad\alpha>0.
```

The other parameters are held fixed only for this hypothetical rescaling; all parameters can evolve simultaneously during training.

Differentiating with respect to $`\alpha`$ at $`\alpha=1`$ gives Euler's identity

```math
(D_w f_\ell)w_\ell=kf_\ell.
```

Using gradient flow on $`w_\ell`$,

```math
\begin{aligned}
k\overline{\mathcal H}_\ell
&=\left\langle p_i^T(D_wf_\ell)w_\ell\right\rangle_i\\
&=w_\ell^T\left\langle(D_wf_\ell)^Tp_i\right\rangle_i\\
&=w_\ell^T\partial_\tau w_\ell\\
&=\frac12\partial_\tau\|w_\ell\|^2.
\end{aligned}
```

Therefore,

```math
\boxed{
\overline{\mathcal H}_\ell
=\frac{1}{2k}\partial_\tau\|w_\ell\|^2.
}
```

Equivalently, the time-integrated balance law is

```math
\boxed{
\frac{1}{2k}\|w_\ell(\tau)\|^2
-\int_0^\tau ds\,\overline{\mathcal H}_\ell(s)
=\frac{1}{2k}\|w_\ell(0)\|^2.
}
```

This is not conservation of the Hamiltonian itself. Homogeneity is a property of the local parameterization, not a requirement that the velocity field be linear in the activations.

### 3. Application to the nonlinear ResNet

Consider our original nonlinear residual velocity,

```math
f_\ell(h)=B_\ell\tanh(A_\ell h+b_\ell)+c_\ell.
```

This is homogeneous of degree one in the velocity parameters $`w_\ell=(B_\ell,c_\ell)`$, regardless of the nonlinearity:

```math
f_\ell(h;A_\ell,\alpha B_\ell,b_\ell,\alpha c_\ell)
=\alpha f_\ell(h;A_\ell,B_\ell,b_\ell,c_\ell).
```

The general result therefore immediately gives

```math
\boxed{
\overline{\mathcal H}_\ell
=\frac12\partial_\tau
\left(\|B_\ell\|_F^2+\|c_\ell\|^2\right).
}
```

We can also derive this directly. Writing $`\phi_i=\tanh(A_\ell h_i+b_\ell)`$, the relevant GD equations are

```math
\partial_\tau B_\ell=\langle p_i\phi_i^T\rangle_i,
\qquad
\partial_\tau c_\ell=\langle p_i\rangle_i.
```

Consequently,

```math
\begin{aligned}
\frac12\partial_\tau(\|B_\ell\|_F^2+\|c_\ell\|^2)
&=\mathrm{Tr}(B_\ell^T\partial_\tau B_\ell)
+c_\ell^T\partial_\tau c_\ell\\
&=\langle p_i^TB_\ell\phi_i+p_i^Tc_\ell\rangle_i\\
&=\langle p_i^Tf_\ell(h_i)\rangle_i\\
&=\overline{\mathcal H}_\ell.
\end{aligned}
```

The corresponding time-integrated invariant is

```math
\boxed{
\frac12\left(\|B_\ell(\tau)\|_F^2+\|c_\ell(\tau)\|^2\right)
-\int_0^\tau ds\,\overline{\mathcal H}_\ell(s)
=\frac12\left(\|B_\ell(0)\|_F^2+\|c_\ell(0)\|^2\right).
}
```

The proof also holds for any differentiable activation function in place of tanh, at arbitrary hidden width. Indeed, writing $`f_\ell=\sum_{a=1}^m B_{\ell,:,a}\phi_{\ell,a}+c_\ell`$, we have the neuron-wise identity

```math
\boxed{
\frac12\partial_\tau\|B_{\ell,:,a}\|^2
=\left\langle p_i^TB_{\ell,:,a}\phi_{\ell,a}(h_i)\right\rangle_i.
}
```

Each neuron's contribution to the Hamiltonian determines the growth rate of its outgoing weight norm. None of these identities requires freezing the feature parameters $`A_\ell,b_\ell`$, small initialization, linear activations or centroid alignment.

### 4. Connection to iterative inference

A motivation is the observation of layerwise iterative refinement in [Residual Connections Encourage Iterative Inference](https://arxiv.org/abs/1710.04773) ([PDF](https://arxiv.org/pdf/1710.04773)) (Jastrzębski et al.). In our continuous-depth setting, evaluate the same differentiable endpoint loss at intermediate depths, defining

```math
\mathcal L_\ell(\tau)=\langle L_i(h_i(\ell,\tau))\rangle_i.
```

Assume that the same loss (including any fixed output readout) is defined on these activations. Then, at fixed training time,

```math
\boxed{
\partial_\ell\mathcal L_\ell
=\left\langle\nabla_h L_i(h_i(\ell))^Tf_\ell(h_i)\right\rangle_i.
}
```

Integrating this relation gives the exact continuous-depth counterpart of the recursive first-order loss expansion:

```math
\mathcal L_1=\mathcal L_\ell+
\int_\ell^1 ds\,
\left\langle \nabla_h L_i(h_i(s))^T f_s(h_i(s))\right\rangle_i.
```

Minimizing the final loss alone does not imply that the integrand is negative at every depth.

At the output boundary the canonical momentum coincides with the negative local loss gradient:

```math
p_i(1)=-\nabla_hL_i(h_i(1)).
```

Hence

```math
\boxed{
\left.\partial_\ell\mathcal L_\ell\right|_{\ell=1}
=-\left\langle p_i(1)^Tf_1(h_i(1))\right\rangle_i
=-\overline{\mathcal H}_1.
}
```

For a homogeneous parameterization, this immediately implies

```math
\boxed{
\left.\partial_\ell\mathcal L_\ell\right|_{\ell=1}
=-\frac{1}{2k}\partial_\tau\|w_1\|^2.
}
```

In particular, for the nonlinear tanh ResNet,

```math
\boxed{
\left.\partial_\ell\mathcal L_\ell\right|_{\ell=1}
=-\frac12\partial_\tau
\left(\|B_1\|_F^2+\|c_1\|^2\right).
}
```

Whenever the final velocity-weight norms grow during training, extending inference infinitesimally using the final velocity field reduces the training loss. More explicitly, if we freeze the trained parameters and extend the final activations by $`h_i(1)+\epsilon f_1(h_i(1))`$, the corresponding first-order loss change is

```math
\Delta\mathcal L
=-\frac{\epsilon}{2}\partial_\tau
\left(\|B_1\|_F^2+\|c_1\|^2\right)+O(\epsilon^2),
\qquad\epsilon>0.
```

This is an exact boundary relation for gradient flow and infinitesimal inference extension. At intermediate depths the canonical momentum contains the downstream propagation and need not coincide with the negative gradient of the local loss. The result does not yet establish monotonic growth of the velocity-weight norms, improved test performance, or a benefit from repeated finite residual blocks.

These are natural next questions: when does the Hamiltonian remain positive in later layers, and to what extent does its sign predict successful inference-time layer repetition?

## References

- Jastrzębski, S., Arpit, D., Ballas, N., Verma, V., Che, T., & Bengio, Y. (2018). *Residual Connections Encourage Iterative Inference*. International Conference on Learning Representations (ICLR). [arXiv:1710.04773](https://arxiv.org/abs/1710.04773) · [PDF](https://arxiv.org/pdf/1710.04773) (first posted 2017).
