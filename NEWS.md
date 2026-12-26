0.5.10-DEV (fork: hirothreading/LinearRationalExpectations.jl)
=====
- generalized Schur solver: rows of the pencil that involve a single variable (exogenous processes) are taken
  out before the decomposition when the variable is a state variable and its eigenvalue is stable (deflation.jl), if there
  are at least two of them; `gges` works on the rest and the solution of the whole is completed from its Schur vectors.
  Same solution to rounding, faster (Smets and Wouters (2007), a pencil of 32 with 9 such rows: 0.20 to 0.12 ms). The
  eigenvalues are still all in `results.eigenvalues`: those taken out first (all stable), then the others, stable ones first.
  Any other outcome than a clear success (Blanchard-Kahn failure, LAPACK error, a possible eigenvalue 0/0, an
  ill-conditioned solution: norm of the forward variables' coefficients above 200, or three or more eigenvalues
  within 1e-3 of the stability radius) is left to the whole pencil, so the exceptions and the eigenvalues stored with
  them are unchanged. `GeneralizedSchurOptions(deflation = false)` always solves the whole pencil: needed by a caller that
  reads the Schur vectors in the workspace. Its default is `DEFLATION[]`, `false` if the environment variable
  `LRE_DEFLATION` is `0` when the package is loaded.
- new `lyapunov_symm!(Σ, A, B, ws; unit_root_threshold, complex_threshold)`, a port of MATLAB Dynare
  7.2's matrix_solver/lyapunov_symm.m (method 0): the eigenvalues of modulus above
  `unit_root_threshold` (MATLAB: `2 - qz_criterium`) are dropped and the finite `U2*X22*U2'` is
  returned (no NaN); a 1 x 1 `A` gives `B/(1 - A^2)`; `unit_root_schur_vectors(ws, k)` gives the Schur
  vectors of the unit roots. `extended_lyapd!` (unchanged radius: squared modulus >= `criterium`,
  default 1 - 1e-6, now a keyword) takes its trends from the ordering (`sdim`) instead of testing the
  diagonal again: a root at -1 or between the two radii, or a complex pair near the unit circle, was
  ordered one way and solved the other. `extended_lyapd_core!` has an optional count of leading trends
  and a `complex_threshold` keyword (defaults: the old behaviour).
- generalized Schur solver: the pencil D x_{t+1} = E x_t is laid out as in MATLAB Dynare 7.2's
  dyn_first_order_solver.m (state variables: purely backward, then both backward and forward;
  forward variables: both, then purely forward; the current value of a variable that is both
  backward and forward goes to E, not D): with the same Jacobian, D and E are MATLAB's to rounding
  (rows from the QR decomposition of the static columns included), so are the well-determined
  generalized eigenvalue pairs (alpha, beta); pairs at the rounding level of a numerically singular
  pencil still depend on the LAPACK. The solution is unchanged up to rounding. New fields
  `Indices.backward_pencil`, `Indices.forward_pencil`. Test against a pencil written by MATLAB
  (test/models/pencil_layout).

0.5.9-DEV (fork: hirothreading/LinearRationalExpectations.jl)
=====
- generalized Schur solver: a real generalized eigenvalue alpha/beta with abs(alpha) and abs(beta)
  both at most `GeneralizedSchurOptions.zero_threshold` (default 1e-6, MATLAB Dynare's
  `qz_zero_threshold`) raises `QZZeroEigenvalueException` (MATLAB Dynare: error code 7), before the
  Blanchard-Kahn conditions are checked; a negative threshold disables the test

0.5.8-DEV (fork: hirothreading/LinearRationalExpectations.jl)
=====
- extended_lyapd!: order the Schur form with FastLapackInterface's preset `ed` selection
  instead of a closure, so it works on aarch64 (Apple silicon). Requires FastLapackInterface >= 2.0.4.
- add tests that actually call extended_lyapd! (stable and unit-root cases)

0.5.7
=====
- adding support for purely backward linear models

0.5.6
=====
- fixing variance of stationary variables in an otherwise nonstationary model

0.5.5
=====
- fixing autocovariance for general patterns of stationary variables

0.5.4
=====
- fixing autocorrelation for nonstationary models

0.5.3
=====
- remove debugging instructions

0.5.2
=====
- fix MKL compatibilty in remove_static!

0.5.1
=====
- check for static variables before removing them

0.5.0
=====
- API update

0.4.0
=====
- redesign and optimization
0.3.0
=====
- switch to FastLapackInterface v1
- refactor code accordingly

0.2.2
=====
- fix bug in computation of autocovariance
- store eigenvalues in LinearRationalExpectationsResults.

0.2.1
=====
- adding a version of sqrt robust to small numerical noize around zero

0.2.0
=====
- adding functions to compute unconditional moments

0.1.3
======
- Moving project from https://git.dynare.org/DynareJulia/LinearRationalExpectations.jl to https://github.com/DynareJulia/LinearRationalExpectations.jl
- Adding project to Julia's General Registry
