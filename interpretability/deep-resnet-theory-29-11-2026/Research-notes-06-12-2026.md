# Centroid transport, contraction, and rotation about an off-center target

How does a residual network move a class toward a target while reducing its spread? For a particular choice of trainable parameters, we can solve for every sample at every depth and training time. A factorized affine block gives a useful comparison: it can learn to turn the same cloud, even when its initial velocity is zero and its initial feature metric is isotropic.

## 1. Expand about the class centroid

Let $x_i\in\mathbb R^d$ be the inputs, $T$ their common target, $s\in[0,1]$ depth, and $\tau$ training time. Write $\langle\cdot\rangle_i$ for the sample average and define

$$
\bar x=\langle x_i\rangle_i,\qquad
\Sigma_0=\langle(x_i-\bar x)(x_i-\bar x)^\top\rangle_i,\qquad
\mathcal L(\tau)=\tfrac12\langle\|h_i(1,\tau)-T\|^2\rangle_i.
$$

Choose a trainable centroid displacement $a(\tau)$ and a directly trained matrix field $U(s,\tau)$. The model is

$$
\begin{aligned}
c(s,\tau)&=\bar x+s\,a(\tau),\\
\partial_s h_i(s,\tau)&=a(\tau)+U(s,\tau)\big[h_i(s,\tau)-c(s,\tau)\big],
\qquad h_i(0,\tau)=x_i.
\end{aligned}
$$

In ordinary affine coordinates this sets the bias to $a(\tau)-U(s,\tau)c(s,\tau)$. The straight centroid path is a modeling assumption. Initialize $a(0)=0$ and $U(s,0)=0$, so the network starts at the identity.

Set $\xi_i(s,\tau)=h_i(s,\tau)-c(s,\tau)$. Subtracting $\partial_s c(s,\tau)=a(\tau)$ gives

$$
\partial_s\xi_i(s,\tau)=U(s,\tau)\xi_i(s,\tau),\qquad
\xi_i(0,\tau)=x_i-\bar x.
$$

The input displacements average to zero and all evolve by the same linear map. Thus $\langle\xi_i(s,\tau)\rangle_i=0$ at every depth, verifying that $c(s,\tau)$ is the actual centroid.

## 2. Solve the training dynamics

At the endpoint, $h_i(1,\tau)-T=\bar x+a(\tau)-T+\xi_i(1,\tau)$. Squaring and averaging kills the cross term:

$$
\mathcal L(\tau)=
\tfrac12\|\bar x+a(\tau)-T\|^2+
\tfrac12\langle\|\xi_i(1,\tau)\|^2\rangle_i.
$$

The second term depends only on $U$. With the Euclidean metric on $a$ and the depth-integrated Frobenius metric on $U$, both at unit learning rate, the centroid equation integrates immediately:

$$
\partial_\tau a(\tau)=T-\bar x-a(\tau),\qquad
a(\tau)=(1-e^{-\tau})(T-\bar x).
$$

For the centered term, let $M(1,s;\tau)$ propagate displacements from depth $s$ to the output and let $\Sigma(s,\tau)=\langle\xi_i(s,\tau)\xi_i(s,\tau)^\top\rangle_i$. Varying $U$ gives

$$
\delta\xi_i(1,\tau)=\int_0^1 M(1,s;\tau)\,\delta U(s,\tau)\,\xi_i(s,\tau)\,ds.
$$

Insert this into $\delta\mathcal L=\langle\xi_i(1,\tau)^\top\delta\xi_i(1,\tau)\rangle_i$ and use $\xi_i(1,\tau)=M(1,s;\tau)\xi_i(s,\tau)$. The negative coefficient of $\delta U$ in the Frobenius inner product is

$$
\partial_\tau U(s,\tau)=-M(1,s;\tau)^\top M(1,s;\tau)\Sigma(s,\tau).
$$

Try $U(s,\tau)=W(\tau)$ symmetric and commuting with $\Sigma_0$. Then $M(1,s;\tau)=e^{(1-s)W(\tau)}$ and $\Sigma(s,\tau)=e^{2sW(\tau)}\Sigma_0$. Substituting shows exactly where the depth dependence cancels:

$$
\partial_\tau W(\tau)
=-e^{2(1-s)W(\tau)}e^{2sW(\tau)}\Sigma_0
=-e^{2W(\tau)}\Sigma_0.
$$

Since $W$ commutes with its derivative, $\partial_\tau e^{-2W(\tau)}=2\Sigma_0$. Integrating from $W(0)=0$ gives $W(\tau)=-\tfrac12\log(I+2\tau\Sigma_0)$. This matrix is symmetric and shares the eigenvectors of $\Sigma_0$, verifying the ansatz. The full solution is

$$
\boxed{
h_i(s,\tau)=
\bar x+s(1-e^{-\tau})(T-\bar x)
+(I+2\tau\Sigma_0)^{-s/2}(x_i-\bar x).
}
$$

The first two terms transport the centroid. Along an input covariance eigenvector with variance $\lambda$, the displacement shrinks by $(1+2\tau\lambda)^{-s/2}$. Thus different principal directions contract at different rates while their axes stay fixed.

## 3. Why the factorized model can turn the cloud

In the factorized affine comparison the velocity is $B(Ah+b)+d_{\rm out}$, with all four factors and biases independently trained. At each $(s,\tau)$, the effective matrix is $U=BA$ and the effective bias is $Bb+d_{\rm out}$. Averaging and subtracting the forward equation gives

$$
\partial_s c=B(Ac+b)+d_{\rm out},\qquad
\partial_s\xi_i=BA\,\xi_i.
$$

Here the centroid path is learned through the same factors that deform the cloud. To see the consequence on the first update, initialize $A(s,0)=A_0(s)$ and $B=b=d_{\rm out}=0$. All samples pass unchanged through depth, so the downhill endpoint force at every layer is $T-x_i$. Differentiating the squared loss with respect to $B$ gives

$$
\partial_\tau B(s,0)
=\langle(T-x_i)(A_0(s)x_i)^\top\rangle_i
=\big[(T-\bar x)\bar x^\top-\Sigma_0\big]A_0(s)^\top.
$$

Since $B(s,0)=0$, the product rule gives $\partial_\tau U(s,0)=(\partial_\tau B(s,0))A_0(s)$. Choose orthonormal columns, $A_0(s)^\top A_0(s)=I$, and decompose $U=S+K$ into its symmetric and antisymmetric parts. The covariance contribution to $\partial_\tau U(s,0)$ is symmetric, leaving

$$
\boxed{
2\,\partial_\tau K(s,0)
=(T-\bar x)\bar x^\top-\bar x(T-\bar x)^\top.
}
$$

Thus an off-center target generates an initial rotational component when the displacement to the target and the input mean are nonparallel. This is an exact first-update result for the factorized affine model. In the animation, the turn of the covariance ellipse also includes shear: $\partial_s\Sigma=U\Sigma+\Sigma U^\top$, so symmetric strain can turn the principal axis of a cloud elongated obliquely to that strain.

## 4. Inference at two training checkpoints

<img src="./animations/orthonormal-inference.gif" alt="Layerwise inference for the tanh ResNet, factorized affine model, and tied analytic solution at GD steps 20 and 120,000" width="800">

Each frame advances one layer with the weights fixed. Blue points are the same 32 inputs from one crescent class, orange tracks their centroid, and the cross marks $T=(1,2)$. The input mean is approximately $(0.573,-0.795)$. Both numerical networks have 64 residual layers, hidden width 64, residual-stream dimension 2, residual step $1/64$, and full-batch GD rate $\eta=0.5$. They use identical orthonormal-column input matrices and zero output matrices and biases. The nonlinear block uses $B\tanh(Ah+b)+d_{\rm out}$.

The analytic panel evaluates the boxed solution from section 2 using the measured input mean and covariance, $s=\ell/64$, and the comparison clock $\tau=n\eta/64$ at GD step $n$. No rate was fitted. This panel solves the tied model with direct gradient flow on $(a,U)$; the other two panels are numerical forward passes through their respective trained weights.

| Output measurement | Tanh ResNet | Factorized affine | Tied analytic |
|---|---:|---:|---:|
| Turn of the major covariance axis from input to output, step 20 | 34.5° | 36.3° | 0° |
| Within-class RMS radius, step 120,000 | 0.0109 | 0.0106 | 0.0326 |

The RMS radius is $\sqrt{\mathrm{tr}\Sigma(1,\tau)}$. In this run the tied model captures transport and contraction, while the factorized model also reproduces the early turn and the final width of the nonlinear cloud to within about 3%.
