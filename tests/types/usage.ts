// Type-checked by tests/docs.test.js against types/, through the package's
// own name, as a TypeScript user would import it.
import { createRng, distributions, gamma, help, normal, poisson, special, version } from '@tangent.to/proba';
import type { Distribution, Rng, RngState } from '@tangent.to/proba';

const params = { mu: 0, sigma: 1 };
normal.validate(params);
const lp: number = normal.logpdf(1.3, params);
const grad: { dx: number; dmu: number; dsigma: number } = normal.dlogpdf(1.3, params);
const rng: Rng = createRng(42);
const draws: number[] = gamma.sampleN({ alpha: 2, beta: 0.5 }, rng, 10);
const k: number = poisson.quantile(0.5, { lambda: 3 });
const [lo, hi]: [number, number] = gamma.support({ alpha: 2, beta: 0.5 });
const state: RngState = rng.getState();
rng.setState(state);
const z: number = special.normalQuantile(0.975);
const pois: Distribution<{ lambda: number }, { dlambda: number }> = distributions.poisson;
const text: Promise<string> = help('normal');
const s: string = version;
// @ts-expect-error: gamma takes shape and rate { alpha, beta }, not scipy's { a, scale }
gamma.cdf(1, { a: 2, scale: 1 });
export { lp, grad, draws, k, lo, hi, z, pois, text, s };
