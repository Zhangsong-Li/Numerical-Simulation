# Numerical Simulation

Finite-sample detection experiments for Zhangsong Li, [*The Algorithmic Phase Transition in Correlated Spiked Models*](https://arxiv.org/abs/2511.06040).

The experiments compare four tests for distinguishing a pair of spiked matrices from independent Gaussian noise. The trace statistic uses the paper's decoration weights and allows repeated vertices in a closed walk. The paper's simple-cycle count excludes those repetitions. The plots show finite-sample performance of the approximation.

## Reproduce the experiments

Run either command from the repository root with [Node.js](https://nodejs.org/) (tested with v24.22.3). Both scripts use only built-in modules.

```sh
node correlated_spiked_wigner_simulation.js
node correlated_spiked_wishart_simulation.js
```

| Model | Dimensions | Common signal strength | Walk length | Probes | Trials per hypothesis per point | Seed |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Wigner](correlated_spiked_wigner_simulation.js) | 220 by 220 | 0.65 to 0.95 | 24 | 12 | 120 | 20260603 |
| [Wishart](correlated_spiked_wishart_simulation.js) | 120 by 480 | 0.30 to 0.60 | 18 | 10 | 100 | 20260604 |

Both grids use steps of 0.05 with $\lambda=\mu$. The coordinate pairs $(x_i,y_i)$ are independent across $i$, with symmetric Rademacher marginals and $\mathbb{E}[x_i y_i]=\rho=0.99$.

The Wigner script writes to `simulation_results/` and the Wishart script to `wishart_simulation_results/`. Each run writes a CSV table of summary statistics, an SVG power plot and a JSON configuration. Running the same script again replaces those files. Use `--outdir=...` to keep runs separate.

For a quick check with fewer trials, run

```sh
node correlated_spiked_wigner_simulation.js --n=40 --trials=10 --grid=0.65,0.95 --outdir=quick-wigner
node correlated_spiked_wishart_simulation.js --n=40 --trials=10 --grid=0.30,0.60 --outdir=quick-wishart
```

## Detection statistics

For Wigner, the scripts use $X=\lambda xx^\top/\sqrt n+W$ and $Y=\lambda yy^\top/\sqrt n+Z$ with independent symmetric Gaussian noises. The code zeros the diagonals of both observations before computing all four scores. Set $G_X=X$ and $G_Y=Y$ after this step.

For Wishart, $X=\sqrt{\lambda/n}\,xu^\top+W$ and $Y=\sqrt{\lambda/n}\,yv^\top+Z$ with independent standard Gaussian right factors and noise entries. The two walk statistics use $G_X=\operatorname{offdiag}(XX^\top)/\sqrt N$ and $G_Y=\operatorname{offdiag}(YY^\top)/\sqrt N$. Each Gram edge sums over a sample index, which can recur on later steps. The other two scores use the original observations.

Define the two-state lift

$$
B=\frac{\lambda}{\sqrt n}
\begin{pmatrix}
G_X & \rho G_X \\
\rho G_Y & G_Y
\end{pmatrix}.
$$

1. **Decorated walk trace.** Average $z^\top B^\ell z$ over independent Rademacher probes $z$ to estimate $\operatorname{tr}(B^\ell)$. The CSV labels are `decorated_cycle` and `decorated_bipartite_cycle`.
2. **Lifted walk.** Estimate the largest singular value of $B$.
3. **Single-matrix spectral test.** Take the larger of the two leading eigenvalue estimates, using $X/\sqrt n$ and $Y/\sqrt n$ for Wigner or $XX^\top/N$ and $YY^\top/N$ for Wishart.
4. **Cross-product test.** Estimate the largest singular value of $XY/n$ for Wigner or $XY^\top/N$ for Wishart.

The spectral scores use a fixed number of power iterations. For each method at each grid point, the rejection threshold is the empirical 95th percentile of the null scores. Power is the fraction of independent planted trials above this threshold. The 5% level is nominal. AUC is the fraction of planted-null pairs in which the planted score is higher, with half credit for ties.

The vertical reference for correlated detection is $\lambda^2(1+\rho^2)=1$ for Wigner and $\lambda^2(1+\rho^2)=n/N$ for Wishart. These are theoretical references for the paper's algorithm. The simulations do not establish a phase transition for the walk approximation.
