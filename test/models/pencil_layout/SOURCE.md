# pencil_layout fixture

Written by make_fixture.m (run_fixture.sh) with MATLAB Dynare 7.2, MATLAB 26.1.0.3276743 (R2026a) Update 3, MACA64, 2026-12-21.

- `D.txt`, `E.txt`: the pencil `mjdgges(E, D, ...)` of `dyn_first_order_solver.m`
- `g1.txt`: the dynamic Jacobian it received (columns: y(-1), y, y(+1) for all endogenous variables in declaration order, then the shocks)
- `lead_lag_incidence.txt`: `M_.lead_lag_incidence`
- `ghx.txt`, `ghu.txt`, `order_var.txt`: `oo_.dr` (rows in `order_var`; ghx columns: the state variables in `order_var` order)

Numbers written with %.17g, one row per line, separated by spaces.
