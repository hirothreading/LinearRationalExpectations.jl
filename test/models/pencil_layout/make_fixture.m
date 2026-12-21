% Writes the QZ pencil (D, E) of dyn_first_order_solver.m (Dynare 7.2, through a copy that logs them, see
% run_fixture.sh), the dynamic Jacobian and the decision rule of pencil_layout.mod, for the tests of
% LinearRationalExpectations. No value is typed in here.
global QZ8LOG M_ oo_ options_
QZ8LOG = {};
dynare pencil_layout noclearall nograph
assert(numel(QZ8LOG) == 1, 'one call of the first-order solver expected');
L = QZ8LOG{1};
out = getenv('OUT_DIR');
wr('D', L.D, out); wr('E', L.E, out); wr('g1', L.g1, out);
wr('lead_lag_incidence', M_.lead_lag_incidence, out);
wr('ghx', oo_.dr.ghx, out); wr('ghu', oo_.dr.ghu, out);
wr('order_var', oo_.dr.order_var', out);
fid = fopen(fullfile(out, 'SOURCE.md'), 'w');
fprintf(fid, '# pencil_layout fixture\n\nWritten by make_fixture.m (run_fixture.sh) with MATLAB Dynare %s, MATLAB %s, %s, %s.\n\n', ...
        dynare_version(), version(), computer(), datestr(now, 'yyyy-mm-dd'));
fprintf(fid, '- `D.txt`, `E.txt`: the pencil `mjdgges(E, D, ...)` of `dyn_first_order_solver.m`\n');
fprintf(fid, '- `g1.txt`: the dynamic Jacobian it received (columns: y(-1), y, y(+1) for all endogenous variables in declaration order, then the shocks)\n');
fprintf(fid, '- `lead_lag_incidence.txt`: `M_.lead_lag_incidence`\n');
fprintf(fid, '- `ghx.txt`, `ghu.txt`, `order_var.txt`: `oo_.dr` (rows in `order_var`; ghx columns: the state variables in `order_var` order)\n');
fprintf(fid, '\nNumbers written with %%.17g, one row per line, separated by spaces.\n');
fclose(fid);
fprintf('nstatic %d npred %d nboth %d nfwrd %d\n', M_.nstatic, M_.npred, M_.nboth, M_.nfwrd);
disp(oo_.dr.eigval.')

function wr(name, A, out)
fid = fopen(fullfile(out, [name '.txt']), 'w');
for i = 1:size(A, 1)
    fprintf(fid, '%s\n', strjoin(arrayfun(@(v) sprintf('%.17g', v), A(i, :), 'UniformOutput', false), ' '));
end
fclose(fid);
end
