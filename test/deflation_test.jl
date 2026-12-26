# The deflated pencil (deflation.jl) against the whole pencil: the same solution, eigenvalues and exceptions.
using LinearRationalExpectations: UnstableSystemException, UndeterminateSystemException

# a generator of random numbers that gives the same numbers in every Julia version and on every machine (splitmix64; integer
# and exactly rounded operations only): the streams of Random's rand, randn and randperm are not stable
mutable struct SplitMix; state::UInt64; end
function next!(g::SplitMix)
    g.state += 0x9e3779b97f4a7c15
    z = g.state
    z = (z ⊻ (z >> 30))*0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27))*0x94d049bb133111eb
    return z ⊻ (z >> 31)
end
uniform(g::SplitMix) = (next!(g) >> 11)*2.0^-53
uniform(g::SplitMix, n::Int) = [uniform(g) for _ in 1:n]
# the sum of 12 uniform numbers minus 6: mean 0, variance 1
normal(g::SplitMix) = (s = -6.0; for _ in 1:12; s += uniform(g); end; s)
normal(g::SplitMix, n::Int...) = (x = zeros(n...); for i in eachindex(x); x[i] = normal(g); end; x)
function permutation(g::SplitMix, n::Int)
    p = collect(1:n)
    for i in n:-1:2
        j = 1 + Int(next!(g) % UInt64(i)); p[i], p[j] = p[j], p[i]
    end
    return p
end

@testset "deflated pencil" begin
    deflated(; kw...) = LinearRationalExpectationsOptions(generalized_schur = GeneralizedSchurOptions(; deflation = true, kw...))
    whole(; kw...) = LinearRationalExpectationsOptions(generalized_schur = GeneralizedSchurOptions(; deflation = false, kw...))

    @test GeneralizedSchurOptions().deflation == LRE.DEFLATION[]
    before = LRE.DEFLATION[]
    LRE.DEFLATION[] = false
    @test !GeneralizedSchurOptions().deflation && !LinearRationalExpectationsOptions().generalized_schur.deflation
    LRE.DEFLATION[] = before

    # processes z (nz of them, z_i on its lag and those of z_1 to z_i, `roots` on the diagonal; `chain` = false: its
    # lag only), nb variables with a lag and a lead, nf with a lead only, one purely backward, ns static ones; the
    # variables in a random order
    function random_model(rng; nz, nb, nf, ns, roots, chain = true, scale = 1.0)
        n = nz + nb + nf + 1 + ns
        A, B, C = zeros(n, n), zeros(n, n), zeros(n, n)      # leads, current values, lags
        z = 1:nz
        both = nz .+ (1:nb)
        fwd = nz + nb .+ (1:nf)
        back = nz + nb + nf + 1
        for i in z
            c = 0.5 + uniform(rng)
            B[i, i] = scale*c
            C[i, i] = -scale*c*roots[i]
            if chain && i > 1
                B[i, 1:i-1] = scale*normal(rng, i - 1)
                C[i, 1:i-1] = scale*normal(rng, i - 1)
            end
        end
        rest = nz+1:n
        B[rest, :] = normal(rng, n - nz, n)
        C[rest, [z; both; back]] = normal(rng, n - nz, nz + nb + 1)
        A[rest, [both; fwd]] = normal(rng, n - nz, nb + nf)
        D = normal(rng, n, 2)
        p = permutation(rng, n)      # new position of each variable
        q = invperm(p)
        A, B, C = A[:, q], B[:, q], C[:, q]
        eq = permutation(rng, n)
        A, B, C = A[eq, :], B[eq, :], C[eq, :]
        backward = sort(p[[z; both; back]])
        forward = sort(p[[both; fwd]])
        static = sort(p[nz+nb+nf+2:n])
        jacobian = hcat(C[:, backward], B, A[:, forward], D)
        ws = LinearRationalExpectationsWs("GS", 2, forward, collect(1:n), backward, static)
        return ws, jacobian, n, length(backward)
    end
    function solve_model(ws, jacobian, n, n1, options)
        results = LinearRationalExpectationsResults(n, 2, n1)
        try
            first_order_solver!(results, copy(jacobian), options, ws)
            return results, nothing, ws.solver_ws.deflated.active
        catch err
            return results, err, ws.solver_ws.deflated.active
        end
    end
    # the finite eigenvalues in the same order on both sides, and the number of infinite ones
    function same_eigenvalues(a, b; rtol = 1e-7)
        finite(x) = filter(l -> abs(l) < 1e8, x)
        fa, fb = finite(a), finite(b)
        length(a) == length(b) && length(fa) == length(fb) || return false
        left = copy(fb)
        for l in fa
            k = argmin(abs.(left .- l))
            abs(left[k] - l) <= rtol*max(1, abs(l)) || return false
            deleteat!(left, k)
        end
        return true
    end

    # returns the numbers of solutions, of deflated solutions, of explosive and of indeterminate models, of ill-conditioned
    # solutions
    function compare(rng, count; options = (;), kw...)
        n_ok = n_active = n_unstable = n_undeterminate = n_ill = 0
        for _ in 1:count
            ws, jacobian, n, n1 = random_model(rng; kw...)
            r1, e1, a1 = solve_model(ws, jacobian, n, n1, whole(; options...))
            schur_vectors = copy(ws.solver_ws.solver_ws.schurws.vsr)
            norm_g2 = norm(ws.solver_ws.solver_ws.g2)
            r2, e2, a2 = solve_model(ws, jacobian, n, n1, deflated(; options...))
            @test !a1
            @test typeof(e1) == typeof(e2)
            if e1 !== nothing || !a2
                # the whole pencil decided: the same bits
                @test !a2
                @test isequal(r1.eigenvalues, r2.eigenvalues) && isequal(r1.g1, r2.g1)
                @test ws.solver_ws.solver_ws.schurws.vsr == schur_vectors
            else
                scale = max(1, maximum(abs, r1.g1))
                @test isapprox(r1.g1, r2.g1; rtol = 0, atol = 1e-9*scale)
                @test isapprox(r1.gs1, r2.gs1; rtol = 0, atol = 1e-9*scale)
                @test isapprox(r1.hs1, r2.hs1; rtol = 0, atol = 1e-9*scale)
                @test same_eigenvalues(r1.eigenvalues, r2.eigenvalues)
                # the stable eigenvalues first, as in the ordered decomposition of the whole pencil
                crit = get(options, :criterium, 1 + 1e-6)
                @test all(abs.(r2.eigenvalues[1:n1]) .< crit)
                @test !any(abs.(r2.eigenvalues[n1+1:end]) .< crit)
                # the model's equations
                ids = ws.ids
                g = r2.g1_1
                nc = length(ids.current)
                C = jacobian[:, 1:n1]
                B = jacobian[:, n1 .+ (1:nc)]
                A = jacobian[:, n1 + nc .+ (1:length(ids.forward))]
                @test norm(A*g[ids.forward, :]*g[ids.backward, :] + B*g + C) <= 1e-8*scale^2*max(1, norm(jacobian))
            end
            # an ill-conditioned solution comes from the whole pencil
            ill = e1 === nothing && norm_g2 > 1.01*LRE.MAX_DEFLATED_NORM_G2
            ill && @test !a2
            # and every other solution from the deflated one, if there are rows to take out and no pair close to 0/0
            if e1 === nothing && !a2 && norm_g2 < 0.99*LRE.MAX_DEFLATED_NORM_G2
                jac = copy(jacobian)
                LRE.n_static(ws.ids) > 0 && LRE.remove_static!(jac, ws)
                d, e = LRE.copy_jacobian!(ws.solver_ws, jac)
                threshold = get(options, :zero_threshold, 1e-6)
                w = ws.solver_ws.deflated
                @test length(w.deflated_rows) < LRE.MIN_DEFLATED ||
                      LRE.clustered_eigenvalues(w, length(w.deflated_rows), get(options, :criterium, 1 + 1e-6)) ||
                      !LRE.excludes_zero_eigenvalue(ws.solver_ws.deflated, d, e, threshold)
            end
            n_ill += ill
            n_ok += e1 === nothing
            n_active += a2
            n_unstable += e1 isa UnstableSystemException
            n_undeterminate += e1 isa UndeterminateSystemException
        end
        return n_ok, n_active, n_unstable, n_undeterminate, n_ill
    end

    rng = SplitMix(20261226)
    # the counts tested below only show that every outcome occurs in these models, which are the same everywhere (at 300
    # other seeds none of these limits fails)
    n_ill_all = 0
    # stable processes, on their own lag only and in a chain; every outcome occurs
    for chain in (false, true), (nz, nb, nf, ns) in ((2, 1, 1, 0), (4, 2, 1, 3), (7, 3, 2, 2))
        n_ok, n_active, n_unstable, n_undeterminate, n_ill =
            compare(rng, 150; nz, nb, nf, ns, chain, roots = 1.9 .* uniform(rng, nz) .- 0.95)
        @test n_active > 0
        @test n_unstable > 0 && n_undeterminate > 0
        n_ill_all += n_ill
    end
    @test n_ill_all > 0
    # a unit root and a root equal to zero among the processes: stable with 1 + 1e-6, explosive with 1 - 1e-6
    n_ok, n_active, _, _ = compare(rng, 100; nz = 3, nb = 2, nf = 1, ns = 1, roots = [1.0, 0.0, 0.9])
    @test n_active >= 5
    n_ok, n_active, n_unstable, _ = compare(rng, 100; nz = 3, nb = 2, nf = 1, ns = 1, roots = [1.0, 0.5, 0.9],
                                            options = (; criterium = 1 - 1e-6))
    @test n_unstable >= 10
    # an explosive process stays in the pencil
    n_ok, n_active, n_unstable, _ = compare(rng, 100; nz = 4, nb = 2, nf = 1, ns = 1, chain = false,
                                            roots = [0.5, 1.2, 0.9, 0.3])
    @test n_unstable >= 10
    # seven coupled processes with roots close to 1: the whole pencil can find one of them explosive, and it decides
    n_ok, n_active, _, _ = compare(rng, 100; nz = 7, nb = 3, nf = 2, ns = 0, roots = 1 .- [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 9e-4])
    @test n_ok > 0 && n_active == 0
    # one process only: nothing to gain, the whole pencil
    n_ok, n_active, _, _ = compare(rng, 50; nz = 1, nb = 2, nf = 1, ns = 1, roots = [0.9])
    @test n_ok > 0 && n_active == 0

    # an eigenvalue close to 0/0: equations of the processes scaled by 1e-8 (the pair depends on the ordering), a
    # threshold above every pair, and no test with a negative threshold
    n_ok, n_active, _, _ = compare(rng, 100; nz = 3, nb = 2, nf = 1, ns = 1, chain = false, roots = [0.3, 0.5, 0.9], scale = 1e-8)
    @test n_active == 0
    n_ok, n_active, _, _ = compare(rng, 20; nz = 3, nb = 2, nf = 1, ns = 1, roots = [0.3, 0.5, 0.9],
                                   options = (; zero_threshold = 1e3))
    @test n_ok == 0
    n_ok, n_active, _, _ = compare(rng, 100; nz = 3, nb = 2, nf = 1, ns = 1, chain = false, roots = [0.3, 0.5, 0.9],
                                   options = (; zero_threshold = -1.0))
    @test n_active >= 5

    # the bound behind the exclusion of a 0/0 pair: no ordering of a real Schur form has a smaller pair
    for _ in 1:50
        n = 9
        E, D = normal(rng, n, n), normal(rng, n, n)
        F = schur(E, D)
        y = zeros(n)
        bound = LRE.inverse_bound(F.S, F.T, y)
        @test opnorm(inv(E + D)) <= sqrt(n)*bound*(1 + 1e-10)
        select = abs.(F.α) .< abs.(F.β)
        F2 = ordschur(F, select)
        real_pairs = [max(abs(F2.α[i]), abs(F2.β[i])) for i in 1:n if imag(F2.α[i]) == 0]
        @test all(p -> 2p*sqrt(n)*bound >= 1 - 1e-8, real_pairs)
    end

    # a workspace used for different numbers of rows taken out, and the allocations
    ws, jacobian, n, n1 = random_model(rng; nz = 4, nb = 2, nf = 1, ns = 0, chain = false, roots = [0.5, 0.2, 0.9, 0.3])
    r1, e1, a1 = solve_model(ws, jacobian, n, n1, deflated())
    k = 0
    while !a1 && k < 200
        ws, jacobian, n, n1 = random_model(rng; nz = 4, nb = 2, nf = 1, ns = 0, chain = false, roots = [0.5, 0.2, 0.9, 0.3])
        r1, e1, a1 = solve_model(ws, jacobian, n, n1, deflated())
        k += 1
    end
    @test a1
    d, e = copy(ws.solver_ws.d), copy(ws.solver_ws.e)
    @test LRE.find_deflation!(ws.solver_ws.deflated, d, e, 1.0 + 1e-6) == 4
    i, j = ws.solver_ws.deflated.deflated_rows[1], ws.solver_ws.deflated.deflated_cols[2]
    e[i, j] = 0.1       # two variables in one row: one row fewer at first, taken out after the other one
    @test LRE.find_deflation!(ws.solver_ws.deflated, d, e, 1.0 + 1e-6) == 4
    @test ws.solver_ws.deflated.deflated_rows[1] != i
    e[ws.solver_ws.deflated.deflated_rows[1], n1+1] = 0.1
    @test LRE.find_deflation!(ws.solver_ws.deflated, d, e, 1.0 + 1e-6) <= 3
    r2, e2, a2 = solve_model(ws, jacobian, n, n1, deflated())
    @test a2 && isequal(r1.g1, r2.g1) && isequal(r1.eigenvalues, r2.eigenvalues)
end
