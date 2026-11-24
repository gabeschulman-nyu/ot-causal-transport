# Conditional changes-in-changes: CondOT and OT conditional flow matching

## Setup

Groups $g \in \{C, T\}$, periods $t \in \{0, 1\}$, covariates $X \in \mathcal{X}$ fixed before treatment, outcomes
$Y \in \mathbb{R}^d$. Only the treated group in period 1 is treated. The data are repeated cross-sections: for each
$(g, t)$ we observe draws of $(X, Y)$ from $P^{g,t}$, and no unit appears in both periods. Write $P^{g,t}_x$ for the
law of $Y$ given $X = x$ in cell $(g, t)$.

Untreated outcomes follow $Y_t(0) = h_t(X, U)$ with a latent $U$. The assumptions are

1. Shared response: $h_t(x, \cdot)$ is the same in both groups.
2. Stable latent given $x$: $\mathrm{Law}(U \mid G = g, X = x, t) = \mu_{g,x}$ in both periods. The law of $U$ may
   differ across groups and across $x$.
3. Monotone map: $h_0(x, \cdot)$ is invertible and $k_x = h_1(x, \cdot) \circ h_0(x, \cdot)^{-1} = \nabla_y
   \varphi_x$ for a convex $\varphi_x$.
4. Support: the treated cells' $x$ and $Y$ values in period 0 lie in the support of the controls'.

Under 1 to 3, $k_x$ pushes $P^{C,0}_x$ to $P^{C,1}_x$ and is the gradient of a convex function, so it is the
Brenier map between them (unique by Brenier's theorem). It also pushes $P^{T,0}_x$ to the treated group's
untreated period-1 law:

$$P^{T,1}_x(0) = (k_x)_\# P^{T,0}_x, \qquad P^{T,1}(0) = \int (k_x)_\# P^{T,0}_x \, dP^{T,1}(x).$$

The effect on the treated (ATT) compares $P^{T,1}$ with $P^{T,1}(0)$; for means,
$\mathrm{ATT} = E[Y \mid T, 1] - E_{X \sim P^{T,1}}\big[E[k_X(Y) \mid T, 0, X]\big]$. Without covariates this is the
multivariate changes-in-changes of Torous, Gunsilius and Rigollet; conditioning on $x$ allows the groups to differ in
covariate composition and the map to differ across $x$.

### Effect on the controls

Add a shared treated response, $Y_1(1) = h^{(1)}_1(X, U)$ in both groups, with
$k^{(1)}_x = h^{(1)}_1(x, \cdot) \circ h_0(x, \cdot)^{-1}$ the gradient of a convex function. Then $k^{(1)}_x$ is the
Brenier map from $P^{T,0}_x$ to $P^{T,1}_x$, which are both observed, and

$$P^{C,1}_x(1) = (k^{(1)}_x)_\# P^{C,0}_x.$$

The effect on the controls (ATC) compares $P^{C,1}(1)$ with $P^{C,1}$, and the average effect over both groups in
period 1 is $p_T \, \mathrm{ATT} + p_C \, \mathrm{ATC}$. The ATC needs the support condition in the other direction.

## CondOT

CondOT (Bunne, Krause and Cuturi, 2022) fits the family of maps $k_x = \nabla_y \varphi_\theta(\cdot\,; x)$ with
one network $\varphi_\theta(y; x)$ that is convex in $y$ for every $x$ (a partially input-convex network). It
minimizes the semi-dual of the squared-cost OT problem averaged over conditions,

$$\min_\theta \; E_x\Big[\int \varphi_\theta(y; x)\, dP^{0}_x(y) + \int \varphi^*_\theta(z; x)\, dP^{1}_x(z)\Big],$$

with the convex conjugate $\varphi^*_\theta(z; x) = \sup_y \{\langle y, z \rangle - \varphi_\theta(y; x)\}$
computed by an inner optimization or a second network. Each condition needs samples from both periods. With
discrete cells that holds. With a continuous $x$, each $x$ value appears once, and the objective on samples is
unbounded below (the hub records this for the semi-dual with a covariate context), so continuous covariates need
pairing or smoothing across nearby $x$. Adding the group, $\varphi_\theta(y; x, g)$ fits $k_x$ ($g = C$) and
$k^{(1)}_x$ ($g = T$) in one network.

## OT conditional flow matching

A velocity field $v_\theta(y, s; c)$ on flow time $s \in [0, 1]$, with condition $c = x$ or $c = (x, g)$, is
trained by repeating:

1. draw a condition $c$ and minibatches $y^0_1, \dots, y^0_B \sim P^0_c$ and $y^1_1, \dots, y^1_B \sim P^1_c$;
2. solve the exact OT problem between the two minibatches (squared cost); with equal sizes the plan is a
   permutation $\sigma$;
3. draw $s \sim U[0, 1]$, set $y_s = (1 - s)\, y^0_i + s\, y^1_{\sigma(i)}$, and take a gradient step on
   $\| v_\theta(y_s, s; c) - (y^1_{\sigma(i)} - y^0_i) \|^2$.

The estimated map $\hat k_c(y)$ is the solution at $s = 1$ of $dy/ds = v_\theta(y, s; c)$ from $y$ at $s = 0$.

If step 2 used the population OT coupling, the interpolation $y_s = (1-s) y + s \nabla\varphi_c(y)$ is injective for
$s < 1$ (McCann's displacement interpolation), the conditional velocity is a function of $(y_s, s)$, and the flow
at $s = 1$ is the Brenier map $\nabla \varphi_c$. Minibatch plans approximate that coupling, with a bias toward the
independent coupling that shrinks as $B$ grows. With random pairs in step 2 (plain conditional flow matching), the
flow still pushes $P^0_c$ to $P^1_c$ but is not the Brenier map; since $P^{T,0}_x \neq P^{C,0}_x$ in general, its
counterfactual for the treated is then not the identified one. The network is not constrained to be the gradient of
a convex function; CondOT's network is, by construction.

For continuous covariates, step 2 can pair on the joint cost $|y - y'|^2 + \lambda |x - x'|^2$ over a minibatch drawn
across $x$; as $\lambda$ grows the pairs match units with nearly equal $x$. Conditioning on calendar time adds
$(t, t')$ to $c$ and trains on every untreated pair of years.

`ottransport.flow` implements the flow (ported from `gabeschulman-nyu/tahoe-cic-flow`): FiLM conditioning on the
condition features, exact OT pairing within each condition's minibatch (`coupling="minibatch"`) or random pairing
(`coupling="independent"`), and a fixed-step RK4 integrator. Simulation results are in `docs/results.md`.
