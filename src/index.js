/**
 * @tangent.to/proba - Probability distributions for JavaScript (ESM)
 *
 * Every distribution follows the frozen-object contract in CONTRACT.md:
 * logpdf (source of truth) with analytic gradients (dlogpdf), pdf, cdf,
 * quantile, seedable sampling, moments, support and validation.
 * MIT-licensed infrastructure of the tangent suite; consumed by
 * @tangent.to/ds and @tangent.to/mc.
 */

export { normal } from './normal.js';
export { uniform } from './uniform.js';
export { exponential } from './exponential.js';
export { lognormal } from './lognormal.js';
export { halfnormal } from './halfnormal.js';
export { gamma } from './gamma.js';
export { beta } from './beta.js';
export { studentT } from './studentt.js';
export { chi2 } from './chi2.js';
export { f } from './f.js';
export { bernoulli } from './bernoulli.js';
export { binomial } from './binomial.js';
export { poisson } from './poisson.js';

export { createRng } from './rng.js';
/**
 * Special functions (log-gamma, log-beta, incomplete gamma and beta, error
 * functions and normal CDF) that back the distribution densities and quantiles.
 */
export * as special from './special.js';

export { help } from './help.js';
export { version } from './version.js';

/**
 * The shape of every distribution object (CONTRACT.md). `P` is its parameter
 * object, such as `{ mu, sigma }`, and `G` what `dlogpdf` returns. Methods
 * don't check the parameters: call `validate` once. Call methods on the
 * object (`normal.sampleN(…)`), not detached: some use `this`.
 *
 * @template P, G
 * @typedef {Object} Distribution
 * @property {string} name its export name, such as `'normal'`
 * @property {'continuous'|'discrete'} kind
 * @property {string[]} params the parameter names, in order
 * @property {(params: P) => [number, number]} support `[min, max]`, the bounds of the support
 * @property {(params: P) => void} validate throws an Error on invalid parameters
 * @property {(x: number, params: P) => number} logpdf log density (log pmf if discrete);
 *   -Infinity outside the support
 * @property {(x: number, params: P) => number} pdf `exp(logpdf)` (the pmf if discrete)
 * @property {(x: number, params: P) => number} cdf P(X <= x)
 * @property {(p: number, params: P) => number} quantile inverse cdf, p in [0, 1];
 *   discrete: the smallest k with cdf(k) >= p
 * @property {(x: number, params: P) => G} dlogpdf gradient of logpdf at x, inside the support:
 *   `dx` (continuous only) and `d` + each parameter
 * @property {(x: any, params: { [K in keyof P]: any }) => any} logDensity the log density as a
 *   `@tangent.to/grad` expression: `x` and the parameters may be numbers, arrays or `Var`s;
 *   returns a `Var`, elementwise (the broadcast shape of `x` and the parameters), without
 *   checking the support
 * @property {(params: P, rng: Rng) => number} sample one draw
 * @property {(params: P, rng: Rng, n: number) => number[]} sampleN n draws, as an Array
 * @property {(params: P) => number} mean NaN where undefined
 * @property {(params: P) => number} variance Infinity where it diverges, NaN where undefined
 */

/**
 * A seeded random number generator, from `createRng`.
 *
 * @typedef {Object} Rng
 * @property {() => number} float uniform in [0, 1), 53-bit resolution
 * @property {() => number} int uniform unsigned 32-bit integer
 * @property {() => number} normal standard normal draw
 * @property {<T>(array: ArrayLike<T>) => T[]} shuffle a shuffled copy, the array left as it is
 * @property {number} seed the seed it was created with
 * @property {() => RngState} getState its position, as JSON data
 * @property {(state: RngState) => void} setState move to a position from `getState`, of this
 *   or another generator; throws on anything else
 */

/**
 * A generator's position, from `rng.getState()`: plain JSON data.
 *
 * @typedef {Object} RngState
 * @property {'xoshiro128**'} kind
 * @property {number[]} s the four state words, unsigned 32-bit integers
 * @property {number|null} spare the normal draw held back for the next call, if any
 */

import { normal } from './normal.js';
import { uniform } from './uniform.js';
import { exponential } from './exponential.js';
import { lognormal } from './lognormal.js';
import { halfnormal } from './halfnormal.js';
import { gamma } from './gamma.js';
import { beta } from './beta.js';
import { studentT } from './studentt.js';
import { chi2 } from './chi2.js';
import { f } from './f.js';
import { bernoulli } from './bernoulli.js';
import { binomial } from './binomial.js';
import { poisson } from './poisson.js';
import { createRng } from './rng.js';
import * as special from './special.js';

/**
 * Every distribution, keyed by its name, for looking one up from a string.
 *
 * @example
 * distributions['gamma'].mean({ alpha: 2, beta: 0.5 }); // 4
 */
export const distributions = Object.freeze({
  normal,
  uniform,
  exponential,
  lognormal,
  halfnormal,
  gamma,
  beta,
  studentT,
  chi2,
  f,
  bernoulli,
  binomial,
  poisson,
});

import { help } from './help.js';
import { version } from './version.js';

/**
 * Default export: every distribution by name, the `distributions` registry,
 * `createRng`, `special`, `help` and `version`, bundled for a single import.
 */
export default {
  help,
  version,
  ...distributions,
  distributions,
  createRng,
  special,
};
