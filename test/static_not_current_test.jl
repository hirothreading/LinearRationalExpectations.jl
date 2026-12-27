# The solution for the static variables when a dynamic variable doesn't appear at the current period (only with a lag and a
# lead): the workspace's matrix of the current dynamic variables in the static rows (`b11`) has a column for it that no
# equation fills, and that must be zero. It was allocated without a value, so the static variables got what was in memory.
@testset "static variables with a dynamic variable absent from the current period" begin
    options = LinearRationalExpectationsOptions()
    g = SplitMix(20261227)
    n_solved = 0
    for _ in 1:200
        # variables: 1 a state (lag and current), 2 static, 3 forward (current and lead), 4 with a lag and a lead only
        n = 4
        backward, forward, static = [1, 4], [3, 4], [2]
        C = zeros(n, n); C[:, backward] = normal(g, n, 2)        # lags
        B = normal(g, n, n); B[:, 4] .= 0                          # current values: none of variable 4
        A = zeros(n, n); A[:, forward] = normal(g, n, 2)         # leads
        D = normal(g, n, 1)
        # all the variables current, with a column of zeros for variable 4: the reference
        jacobian_all = hcat(C[:, backward], B, A[:, forward], D)
        ws_all = LinearRationalExpectationsWs("GS", 1, forward, [1, 2, 3, 4], backward, static)
        reference = LinearRationalExpectationsResults(n, 1, length(backward))
        solved = try
            first_order_solver!(reference, copy(jacobian_all), options, ws_all)
            true
        catch e
            e isa Union{LRE.UnstableSystemException, LRE.UndeterminateSystemException} || rethrow()
            false
        end
        solved || continue
        n_solved += 1
        # variable 4 not in the list of the current variables
        jacobian = hcat(C[:, backward], B[:, 1:3], A[:, forward], D)
        ws = LinearRationalExpectationsWs("GS", 1, forward, [1, 2, 3], backward, static)
        # whatever the workspace holds before
        fill!(ws.b11, NaN)
        results = LinearRationalExpectationsResults(n, 1, length(backward))
        first_order_solver!(results, copy(jacobian), options, ws)
        @test all(isfinite, results.g1)
        @test results.g1 ≈ reference.g1 rtol = 1e-10 atol = 1e-12
        # and a second solution with the same workspace gives the same bits
        again = LinearRationalExpectationsResults(n, 1, length(backward))
        first_order_solver!(again, copy(jacobian), options, ws)
        @test again.g1 == results.g1
    end
    @test n_solved >= 20
end
