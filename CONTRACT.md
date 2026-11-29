# The distribution contract

Every distribution in `proba` is a frozen plain object with this shape.

```js
export const normal = Object.freeze({
  name: 'normal',
  kind: 'continuous',            // or 'discrete'
  params: ['mu', 'sigma'],       // canonical parameter names, in order

  support(params),               // -> [min, max] (inclusive where finite)
  validate(params),              // throws Error on invalid parameters

  logpdf(x, params),             // log density (log pmf for discrete);
                                 //   -Infinity outside the support, never NaN
  pdf(x, params),                // exp(logpdf) — may underflow to 0, that is fine
  cdf(x, params),                // P(X <= x)
  quantile(p, params),           // inverse cdf; p in [0,1]; discrete: smallest
                                 //   k with cdf(k) >= p

  dlogpdf(x, params),            // analytic gradients of logpdf:
                                 //   continuous -> {dx, dmu, dsigma, ...}
                                 //   discrete   -> {dp, ...} (no dx)
                                 //   evaluated AT x; NaN outside support is
                                 //   acceptable, gradients must be exact inside

  logDensity(x, params),         // the same log density as a @tangent.to/grad
                                 //   expression: x and any parameter may be a
                                 //   Var; ELEMENTWISE (shaped like x, or the
                                 //   broadcast of x and the parameters); the
                                 //   support is NOT checked (see density.js)

  sample(params, rng),           // one draw using rng from createRng()
  sampleN(params, rng, n),       // Array of n draws

  mean(params),                  // NaN where undefined (Student t nu <= 1, F d2 <= 2)
  variance(params),
});
```

Rules:

- **Parameterizations follow PyMC and Stan**, not scipy's loc/scale:
  - normal {mu, sigma} · lognormal {mu, sigma} (log-scale params) ·
    halfnormal {sigma} · uniform {low, high} · exponential {lambda} (rate) ·
    gamma {alpha, beta} (shape, RATE) · beta {alpha, beta} ·
    studentT {nu, mu, sigma} · chi2 {k} · f {d1, d2} ·
    bernoulli {p} · binomial {n, p} · poisson {lambda}
  - The scipy mapping for each is in `tests_compare-to-scipy/compare_with_scipy.py`.
- **logpdf is the source of truth**: pdf = exp(logpdf); never implement pdf
  separately.
- **logDensity is logpdf on the tape**: the same formula in grad ops, in
  `src/density.js`, one function per distribution, wired into each object.
  Inside the support, on plain numbers, it must agree with `logpdf`, and its
  gradients through grad must agree with `dlogpdf`, in `x` and in every
  parameter (tested). It does not branch on the support, since a branch on a
  `Var` is not differentiable (`uniform` with numeric bounds is the one
  exception); observed data is the caller's to validate. It is elementwise:
  callers reduce.
- **dlogpdf derivative names**: `d` + parameter name (`dmu`, `dsigma`,
  `dalpha`, ...) plus `dx` for continuous distributions. They must match
  central finite differences of logpdf to 1e-5 relative (tested).
- **Numerics**: route all cdf/quantile through `src/special.js`
  (lgamma, gammainc, betainc, erf, normalQuantile, ... and their inverses).
  Do not hand-roll approximations in distribution files.
- **Validation**: `logpdf`, `cdf`, `quantile` and `sample` do not call
  `validate(params)` (hot paths); consumers call it once, at model-build
  time. Out-of-support x must still return -Infinity/0/1 correctly without
  throwing.
- **Edge cases are part of the contract**: logpdf at support boundaries,
  p = 0 and p = 1 quantiles (return support endpoints, possibly ±Infinity),
  degenerate-adjacent parameters (sigma very small, p near 0/1) must not
  return NaN where a correct finite/infinite value exists.
