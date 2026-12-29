# Changelog

## v0.3.0

### Fixes

- Restore second-order accuracy when a pump and a nonlinearity are both present.
  The nonlinear term was evaluated with the field at the beginning of each position-space
  substep, ignoring the change in density caused by the pump, which reduced the method to
  first order in `dt`. It is now evaluated after half of the pump has been added.
- Correct the pump factors in the documentation of the algorithm (`dt/4` instead of `dt/2`).
  The code already used the correct factors.

### Compatibility

- No API changes, but simulations with both a pump and a nonlinearity give different
  numerical results for the same `dt`. Previous results converge to the same solution as
  `dt` decreases. Simulations without a pump or without a nonlinearity are not affected.

## v0.2.1

### Fixes

- Restore backend-specific default random-number generation for stochastic simulations.
  In v0.2.0, the solver passed Julia's CPU RNG explicitly by default, causing GPU noise
  arrays to be generated on the CPU and copied to the GPU at every noise update.
  The default is now `rng=nothing`, which delegates to `randn!(array)` so the array
  backend chooses its generator. Explicit RNGs remain supported.

### Compatibility

- No breaking API changes. Existing calls that omit `rng` automatically benefit from
  the fix. Calls that supply an explicit RNG retain that choice; use an RNG compatible
  with the noise arrays. Default GPU random sequences may differ from v0.2.0.
