# The pencil (D, E) of the generalized Schur solver against the one of dyn_first_order_solver.m (MATLAB
# Dynare 7.2), on a small model with static, purely backward, purely forward variables and variables
# that are both backward and forward, declared in mixed order. Fixture: models/pencil_layout
# (run_fixture.sh, SOURCE.md).
read_matrix(path) = permutedims(reduce(hcat, [parse.(Float64, split(l)) for l in eachline(path) if !isempty(strip(l))]))

@testset "pencil in MATLAB's layout" begin
    dir = joinpath(@__DIR__, "models", "pencil_layout")
    D = read_matrix(joinpath(dir, "D.txt"))
    E = read_matrix(joinpath(dir, "E.txt"))
    g1 = read_matrix(joinpath(dir, "g1.txt"))
    lli = Int.(read_matrix(joinpath(dir, "lead_lag_incidence.txt")))
    ghx = read_matrix(joinpath(dir, "ghx.txt"))
    ghu = read_matrix(joinpath(dir, "ghu.txt"))
    order_var = Int.(vec(read_matrix(joinpath(dir, "order_var.txt"))))
    n = size(lli, 2)
    nx = size(g1, 2) - 3n
    backward = findall(lli[1, :] .> 0)
    current = findall(lli[2, :] .> 0)
    forward = findall(lli[3, :] .> 0)
    static = findall((lli[1, :] .== 0) .& (lli[3, :] .== 0))
    # the Jacobian of LinearRationalExpectations: lags of the backward variables, current values,
    # leads of the forward variables, shocks
    jacobian = hcat(g1[:, backward], g1[:, n .+ current], g1[:, 2n .+ forward], g1[:, 3n .+ (1:nx)])

    ws = LinearRationalExpectationsWs("GS", nx, forward, current, backward, static)
    jac = copy(jacobian)
    LRE.remove_static!(jac, ws)
    LRE.copy_jacobian!(ws.solver_ws, jac)
    @test size(ws.solver_ws.d) == size(D)
    @test isapprox(ws.solver_ws.d, D; rtol = 0, atol = 1e-14)
    @test isapprox(ws.solver_ws.e, E; rtol = 0, atol = 1e-14)
    # the same zeros
    @test (ws.solver_ws.d .== 0) == (D .== 0)
    @test (ws.solver_ws.e .== 0) == (E .== 0)

    # the solution: MATLAB's ghx (rows in order_var, columns the state variables in order_var's
    # order) and ghu
    results = LinearRationalExpectationsResults(n, nx, length(backward))
    first_order_solver!(results, copy(jacobian), LinearRationalExpectationsOptions(), ws)
    nstatic = length(static)
    states = order_var[nstatic .+ (1:length(backward))]
    @test sort(states) == backward
    cols = [findfirst(==(v), backward) for v in states]
    @test isapprox(results.g1_1[order_var, cols], ghx; rtol = 0, atol = 1e-12)
    @test isapprox(results.g1_2[order_var, :], ghu; rtol = 0, atol = 1e-12)
end
