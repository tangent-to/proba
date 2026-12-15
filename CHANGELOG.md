# Changelog

Notable changes to `@tangent.to/proba`. This file starts at 0.2.0; for earlier
releases see the [git history](https://github.com/tangent-to/proba/commits/main)
and the [release tags](https://github.com/tangent-to/proba/releases).

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased]

## [0.2.5] - 2026-12-15

### Added

- `rng.shuffle(array)` returns a shuffled copy (Fisher–Yates on `float`), and leaves the array as it is.

### Added
- `rng.getState()` and `rng.setState(state)`: a generator's position as JSON
  data, so a computation can be saved and resume its draws exactly; nn's
  training checkpoints use it.
- Type definitions, generated from the JSDoc.
- `help(name)` returns an export's documentation, for notebooks and coding
  assistants; `llms.txt` and `llms-full.txt` ship with the package.

### Changed
- grad is accepted from 0.3.2 up to 0.4, instead of exactly 0.3.2, so npm
  installs one copy shared with nn and ds. With the exact pin, a package on
  grad 0.4 got a second copy for proba, and `logDensity` took that
  package's Vars for constants: their gradient was silently zero.

### Fixed

- Binomial and Poisson quantile searches use overflow-safe midpoint arithmetic
  so large counts above 32-bit signed integers terminate cleanly.
- Compiled Poisson and binomial log densities now recompute their count-dependent
  terms when replayed on a new batch. Binomial trial counts also broadcast across
  matrix inputs.
- **grad is pinned to 0.3.1 exactly.** A CDN such as jsdelivr bundles each
  release once, with the dependency versions that were newest at that moment.
  With a `^0.3.0` range, proba 0.2.1 was bundled with grad 0.3.0 and mc 0.12.0
  with grad 0.3.1, so a browser loaded two copies of grad. proba then read mc's
  Vars as constants and every observed likelihood dropped out of the model.
  proba and mc now pin the same grad version and are released together.

### Added
- **`logDensity(x, params)` on every distribution**: the log density as a
  `@tangent.to/grad` expression, elementwise, with `x` and any parameter
  allowed to be a `Var`. One function per distribution in `src/density.js`.
  Inside the support it agrees with `logpdf` on plain numbers, and its
  gradients through grad agree with `dlogpdf` in `x` and in every parameter;
  both are tested. mc's observation models and nn's likelihood losses derive
  from it instead of carrying their own copies.

### Changed
- proba now depends on `@tangent.to/grad` (which depends on
  `@tangent.to/lina`). The browser bundle leaves the suite's packages
  external, as mc's does, so a CDN user loads grad alongside proba.
