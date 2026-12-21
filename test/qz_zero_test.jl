# Test for a generalized eigenvalue close to 0/0 (MATLAB Dynare's mjdgges, info = -30, error
# code 7 of dyn_first_order_solver.m)
using LinearRationalExpectations: check_zero_eigenvalues, QZZeroEigenvalueException

@testset "eigenvalue close to 0/0" begin
    @test GeneralizedSchurOptions().zero_threshold == 1e-6
    @test LinearRationalExpectationsOptions().generalized_schur.zero_threshold == 1e-6

    # the rule: a real pair with abs(alpha) <= threshold and abs(beta) <= threshold
    thr = 1e-6
    @test_throws QZZeroEigenvalueException check_zero_eigenvalues([1.0, 1e-7], [0.0, 0.0], [1.0, 1e-7], thr)
    @test_throws QZZeroEigenvalueException check_zero_eigenvalues([-1e-7], [0.0], [1e-7], thr)
    @test_throws QZZeroEigenvalueException check_zero_eigenvalues([0.0], [0.0], [0.0], thr)
    @test_throws QZZeroEigenvalueException check_zero_eigenvalues([1e-6], [0.0], [1e-7], thr)   # inclusive
    @test_throws QZZeroEigenvalueException check_zero_eigenvalues([1e-7], [0.0], [1e-6], thr)
    @test check_zero_eigenvalues([nextfloat(1e-6)], [0.0], [nextfloat(1e-6)], thr) === nothing
    @test check_zero_eigenvalues([1e-7], [0.0], [1e-5], thr) === nothing          # eigenvalue 0.01
    @test check_zero_eigenvalues([1e-5], [0.0], [1e-7], thr) === nothing          # eigenvalue 100
    @test check_zero_eigenvalues([1e-5], [0.0], [1e-5], thr) === nothing          # absolute, not relative
    # complex pairs are not tested (mjdgges of Dynare 7.2)
    @test check_zero_eigenvalues([5e-13, 5e-13], [1e-12, -1e-12], [1e-12, 1e-12], thr) === nothing
    # a negative threshold disables the test
    @test check_zero_eigenvalues([0.0], [0.0], [0.0], -1.0) === nothing
    e = try
        check_zero_eigenvalues([2e-7], [0.0], [3e-7], thr)
    catch err
        err
    end
    @test e isa QZZeroEigenvalueException && e.alpha == 2e-7 && e.beta == 3e-7 && e.threshold == thr
    @test occursin("0/0", sprint(showerror, e))

    # one variable with a lag and a lead: y(+1) + b y + c y(-1) + u = 0, roots of λ^2 + b λ + c
    function scalar_model(roots, options)
        b = -sum(roots)
        c = prod(roots)
        ws = LinearRationalExpectationsWs("GS", 1, [1], [1], [1], Int[])
        results = LinearRationalExpectationsResults(1, 1, 1)
        jacobian = [c b 1.0 1.0]    # y(-1), y, y(+1), u
        first_order_solver!(results, jacobian, options, ws)
        return results
    end
    default = LinearRationalExpectationsOptions()
    results = scalar_model([0.5, 2.0], default)
    @test results.g1_1[1, 1] ≈ 0.5
    @test sort(abs.(results.eigenvalues)) ≈ [0.5, 2.0]
    @test_throws LRE.UnstableSystemException scalar_model([2.0, 3.0], default)
    @test_throws LRE.UndeterminateSystemException scalar_model([0.25, 0.5], default)
    # the 0/0 test comes before the Blanchard-Kahn conditions (dyn_first_order_solver.m): with a
    # threshold larger than every alpha and beta, each case raises QZZeroEigenvalueException
    large = LinearRationalExpectationsOptions(generalized_schur = GeneralizedSchurOptions(zero_threshold = 1e3))
    @test_throws QZZeroEigenvalueException scalar_model([0.5, 2.0], large)
    @test_throws QZZeroEigenvalueException scalar_model([2.0, 3.0], large)
    @test_throws QZZeroEigenvalueException scalar_model([0.25, 0.5], large)
    # the eigenvalues are stored before the exception
    results = LinearRationalExpectationsResults(1, 1, 1)
    ws = LinearRationalExpectationsWs("GS", 1, [1], [1], [1], Int[])
    @test_throws QZZeroEigenvalueException first_order_solver!(results, [6.0 -5.0 1.0 1.0], large, ws)
    @test sort(abs.(results.eigenvalues)) ≈ [2.0, 3.0]

    # a singular pencil: two variables with a lag and a lead and the same equation twice
    # (det(E - λD) = 0 for every λ), up to a perturbation of 1e-12
    Random.seed!(7)
    row = randn(1, 7)                 # y1(-1), y2(-1), y1, y2, y1(+1), y2(+1), u
    jacobian = vcat(row, row .+ 1e-12 .* randn(1, 7))
    ws = LinearRationalExpectationsWs("GS", 1, [1, 2], [1, 2], [1, 2], Int[])
    results = LinearRationalExpectationsResults(2, 1, 2)
    e = try
        first_order_solver!(results, copy(jacobian), default, ws)
    catch err
        err
    end
    @test e isa QZZeroEigenvalueException
    @test abs(e.alpha) <= 1e-6 && abs(e.beta) <= 1e-6
    # the same pencil with a well separated equation is solved
    jacobian2 = vcat(row, randn(1, 7))
    e2 = try
        first_order_solver!(results, copy(jacobian2), default, ws)
        nothing
    catch err
        err
    end
    @test !(e2 isa QZZeroEigenvalueException)
end
