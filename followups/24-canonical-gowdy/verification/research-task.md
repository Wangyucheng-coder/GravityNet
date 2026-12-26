# GravityNet follow-up checks

Use the existing UU CLI account and a new directory on the authorized ACCEL PC. Run sequentially with one computational thread, no new software or service, and leave unrelated sessions untouched. Require 3 GiB available before a run. Use distinct results for new attempts and retain any failed output. Source and received result bytes are checked separately.

- Replay the existing classical and quantum Galerkin checks for the nonlinear two-polarization Gowdy model. Do not use their previous JSON as a solver input.
- Test the polynomial 3+1 ADM constraint after a positive lapse rescaling. Use all six metric components, two minimally coupled scalar fields, band-limited initial data on a periodic box, and independent normal and tangential smearings. Compare all three brackets with their continuum targets. Repeat using a nearest-neighbor negative control and a modified matter coupling. Check the faster-than-band evolution example on the continuum constraint surface.
- Test the measurement for the endpoint of a specified proper length. Use both a two-level example and the matrices from the two-polarization Hamiltonian. Compare with a commuting control, the naive spectral threshold, and the spectral-crossing limit. Include covariance, normalization, positivity, and coarse/fine integration checks.
- Check the Weyl commutator against the full node Poisson bracket with exact polynomial differential operators. Include a two-site momentum counterexample, the scalar-clock branch identity and the positive length increment whose two threshold projectors are not ordered.
- Check the two-loop matching Hamiltonian with all four pairing labels and a two-level geometry. Verify the matched matrix identity and conditional state projectors, the mismatch and detuning controls, and the short-time coherence-loss coefficients.
- Add a local middle-state penalty and a coflip interaction. Verify the analytic sector gap against full diagonalization, and check absence and reversal of the coflip, symmetry breaking, and the finite-duration preparation formula.

The numerical evidence covers these inputs and tolerances only. The general statements in the accompanying text depend on analytical derivations.
