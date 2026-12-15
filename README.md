# tangent/proba

Probability distributions for JavaScript (ESM). Runs in browsers, Node.js
and Deno. Its one dependency, [`@tangent.to/grad`](https://github.com/tangent-to/grad),
is used only by `logDensity`.

13 distributions (normal, uniform, exponential, lognormal, halfnormal,
gamma, beta, Student t, χ², F, Bernoulli, binomial, Poisson), each with:

- `logpdf` and its analytic gradient `dlogpdf`, with respect to the value
  and every parameter
- `pdf`, `cdf`, `quantile`, built on special functions (log-gamma, digamma,
  regularized incomplete gamma and beta and their inverses, erf/erfc,
  inverse normal CDF)
- seeded sampling (`sample`, `sampleN` with `createRng`, xoshiro128**),
  `mean`, `variance`, `support`, `validate`
- `logDensity`, the log density as a differentiable `@tangent.to/grad`
  expression

## Install

```bash
npm install @tangent.to/proba     # npm
deno add jsr:@tangent/proba       # Deno / JSR
```

Types ship with the package. In a notebook, `await help('normal')` returns
an export's documentation; `llms-full.txt` in the package holds all of it.

## Usage

```javascript
import { createRng, gamma, normal } from '@tangent.to/proba';

normal.logpdf(1.3, { mu: 0, sigma: 1 });       // -1.7639385332046729
normal.dlogpdf(1.3, { mu: 0, sigma: 1 });      // { dx: -1.3, dmu: 1.3, dsigma: 0.69 } (rounded)
gamma.quantile(0.95, { alpha: 2, beta: 0.5 }); // 9.487729036781156

const rng = createRng(42);                     // seeded, reproducible
gamma.sampleN({ alpha: 2, beta: 0.5 }, rng, 1000); // Array of 1000 draws
```

Parameterizations follow PyMC and Stan, not scipy: `gamma {alpha, beta}` is
shape and **rate**, `exponential {lambda}` is a rate, `lognormal {mu, sigma}`
are on the log scale. [CONTRACT.md](./CONTRACT.md) lists every
distribution's parameters and the edge-case behaviour.

Parameters are not checked on each call. Call `dist.validate(params)` once,
when the model is built; it throws on invalid parameters.

## Differentiable log densities

`logDensity(x, params)` is the same log density written in
`@tangent.to/grad` ops: `x` and any parameter may be a `Var`, and the result
is differentiable in all of them. It is elementwise (shaped like `x`; reduce
with `sum` or `mean`) and it does not check the support, since a branch on a
`Var` is not differentiable. Inside the support it agrees with `logpdf`, and
its gradients with `dlogpdf`.

```javascript
import { normal, poisson } from '@tangent.to/proba';
import { compile, exp, mean, neg } from '@tangent.to/grad';

// Gaussian negative log-likelihood with a learned log-scale
const nll = compile((p, d) =>
  neg(mean(normal.logDensity(d.y, { mu: p.mu, sigma: exp(p.logSigma) }))));
nll({ mu: 0.2, logSigma: 0 }, { y: [0.1, -0.4, 1.2, 0.8] });
// { value: 1.1351885332046727, gradient: { mu: -0.225, logSigma: 0.5675 } } (rounded)

// Poisson log-likelihood on a log-rate, elementwise
poisson.logDensity([1, 3, 0, 2], { lambda: exp(0.5) }); // a Var of shape [4]
```

Import `@tangent.to/grad` from the same copy that proba resolves. With two
copies installed, proba treats the other copy's `Var`s as constants and the
gradients are silently zero.

## API

| export | purpose |
| --- | --- |
| `normal`, `uniform`, `exponential`, `lognormal`, `halfnormal`, `gamma`, `beta`, `studentT`, `chi2`, `f`, `bernoulli`, `binomial`, `poisson` | distribution objects ([CONTRACT.md](./CONTRACT.md)) |
| `distributions` | the same, keyed by name |
| `createRng(seed?)` | `{ float, int, normal, shuffle, seed, getState, setState }`; `shuffle(array)` returns a shuffled copy; `getState()` returns JSON that `setState` resumes from |
| `special` | `lgamma`, `digamma`, `lbeta`, `lchoose`, `gammainc`, `gammaincc`, `gammaincInv`, `betainc`, `betaincInv`, `erf`, `erfc`, `normalCdf`, `normalQuantile` |

## Validation

`npm run test:scipy` (needs [uv](https://docs.astral.sh/uv/) and Node)
checks every distribution against `scipy.stats`, two parameter sets each, on
grids over the body and both tails. In the current run, logpdf and cdf agree
within 5e-13, continuous quantiles within 3e-10 (relative), discrete
quantiles exactly, and moments to machine precision. The unit tests check
`dlogpdf` against finite differences and `logDensity` against `logpdf` and
`dlogpdf`.

## Scope

Distribution mathematics only. No model objects, fitting or inference.

## License

MIT.
