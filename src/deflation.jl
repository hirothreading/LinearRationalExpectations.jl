# Deflation of the generalized Schur solver's pencil.
#
# A row of the pencil D x_{t+1} = E x_t that involves one variable only, d x_{t+1} = e x_t (an exogenous
# process, typically), gives an eigenvalue e/d at once. When it is stable and the variable is a state variable, the
# row and the column are taken out, one after the other (a row may involve one variable only once others are out), and
# LAPACK's gges works on the rest: with x1 the variables taken out and x2 the others,
#
#     D11 x1' = E11 x1                      (D11 and E11 lower triangular in the order of removal)
#     D21 x1' + D22 x2' = E21 x1 + E22 x2
#
# so x1' = A1 x1 with A1 = D11 \ E11. With the ordered decomposition Q'E22 Z = S, Q'D22 Z = T and x2 = Z u, the
# unstable part of u is u2 = M x1, where M solves T22 M A1 - S22 M = Q2'(E21 - D21 A1): one small quasi-triangular
# system per variable taken out. The rest is gs_solver!'s formulas (PolynomialMatrixEquations) with the terms in x1.

# fewest rows for which the pencil is deflated: the left Schur vectors and M cost more than a single row saves
const MIN_DEFLATED = 2
# largest Frobenius norm of g2 (the forward variables' coefficients on the states) accepted from a deflated solution. The
# norm of the inverse of the Z22 block of the orthogonal matrix of Schur vectors is sqrt(1 + opnorm(g2)^2), and the
# rounding errors of gges, of the order of eps, reach the solution multiplied by up to its square: with a large g2 the deflated
# and the whole pencil give two solutions that differ by more than rounding, neither of them the better one. Up to this
# norm the two differ by at most about 1e-10 of the largest coefficient (445 000 random models, 6 of them above 1e-11; the
# largest difference grows as the square of the norm); above it the whole pencil decides
const MAX_DEFLATED_NORM_G2 = 200.0
# with three or more eigenvalues this close to the stability radius the decomposition of the whole pencil may move one of them
# across it (by 5e-5 in random models with seven coupled processes), and its Blanchard-Kahn verdict stands
const CLUSTER_DISTANCE = 1e-3

mutable struct DeflatedGsWs
    n::Int                       # order of the pencil
    n1::Int                      # number of state variables
    count::Vector{Int}           # number of variables of each row that are still in the pencil
    colsum::Vector{Int}          # sum of their positions: the position when there is one
    row_in::Vector{Bool}
    col_in::Vector{Bool}
    deflated_rows::Vector{Int}   # in the order of removal
    deflated_cols::Vector{Int}
    rows::Vector{Int}            # what is left, in increasing order
    cols::Vector{Int}
    a1::Matrix{Float64}          # D11 \ E11, lower triangular
    # workspaces for nd variables taken out, reallocated when their number changes
    nd::Int
    s::Matrix{Float64}
    t::Matrix{Float64}
    c::Matrix{Float64}           # E21 - D21 A1
    qc::Matrix{Float64}          # Q'c
    m::Matrix{Float64}
    ma::Matrix{Float64}          # M A1
    g2t::Matrix{Float64}         # Z22' \ [M  -Z12']
    w::Matrix{Float64}           # T11' \ Z11'
    v::Matrix{Float64}           # Z11' \ S11'
    g22::Matrix{Float64}
    z12m::Matrix{Float64}
    g21::Matrix{Float64}
    bound::Vector{Float64}
    luws1::LUWs
    luws2::LUWs
    schurws::GeneralizedSchurWs{Float64}
    active::Bool                 # whether the last solution is a deflated one
end

function DeflatedGsWs(n::Int, n1::Int)
    e = Matrix{Float64}(undef, 0, 0)
    return DeflatedGsWs(n, n1, zeros(Int, n), zeros(Int, n), fill(true, n), fill(true, n), Int[], Int[], Int[], Int[],
                        zeros(n1, n1), -1, e, e, e, e, e, e, e, e, e, e, e, e, zeros(n), LUWs(1), LUWs(1),
                        GeneralizedSchurWs(zeros(1, 1)), false)
end

function resize_deflated!(ws::DeflatedGsWs, nd::Int)
    ws.nd == nd && return ws
    m = ws.n - nd
    ns = ws.n1 - nd
    nf = m - ns
    ws.s = zeros(m, m)
    ws.t = zeros(m, m)
    ws.c = zeros(m, nd)
    ws.qc = zeros(m, nd)
    ws.m = zeros(nf, nd)
    ws.ma = zeros(nf, nd)
    ws.g2t = zeros(nf, nd + ns)
    ws.w = zeros(ns, ns)
    ws.v = zeros(ns, ns)
    ws.g22 = zeros(ns, ns)
    ws.z12m = zeros(ns, nd)
    ws.g21 = zeros(ns, nd)
    ws.luws1 = LUWs(ns)
    ws.luws2 = LUWs(nf)
    ws.schurws = GeneralizedSchurWs(ws.s)
    ws.nd = nd
    return ws
end

"""
    find_deflation!(ws::DeflatedGsWs, d, e, crit) -> number of rows

The rows of the pencil that involve a single variable, one after the other, as long as it is a state variable
(position at most `ws.n1`) with a stable eigenvalue (`abs(e) < crit*abs(d)`): `ws.deflated_rows`,
`ws.deflated_cols`, and the others in `ws.rows`, `ws.cols`.
"""
function find_deflation!(ws::DeflatedGsWs, d::Matrix{Float64}, e::Matrix{Float64}, crit::Float64)
    n = ws.n
    fill!(ws.count, 0)
    fill!(ws.colsum, 0)
    fill!(ws.row_in, true)
    fill!(ws.col_in, true)
    empty!(ws.deflated_rows)
    empty!(ws.deflated_cols)
    @inbounds for j in 1:n
        @simd for i in 1:n
            nz = (d[i, j] != 0.0) | (e[i, j] != 0.0)
            ws.count[i] += nz
            ws.colsum[i] += nz*j
        end
    end
    found = true
    @inbounds while found
        found = false
        for i in 1:n
            ws.row_in[i] && ws.count[i] == 1 || continue
            j = ws.colsum[i]
            j <= ws.n1 && abs(e[i, j]) < crit*abs(d[i, j]) || continue
            push!(ws.deflated_rows, i)
            push!(ws.deflated_cols, j)
            ws.row_in[i] = false
            ws.col_in[j] = false
            @simd for k in 1:n
                nz = (d[k, j] != 0.0) | (e[k, j] != 0.0)
                ws.count[k] -= nz
                ws.colsum[k] -= nz*j
            end
            found = true
        end
    end
    empty!(ws.rows)
    empty!(ws.cols)
    @inbounds for i in 1:n
        ws.row_in[i] && push!(ws.rows, i)
        ws.col_in[i] && push!(ws.cols, i)
    end
    return length(ws.deflated_rows)
end

"""
    inverse_bound(s, t, y)

An upper bound of the infinity norm of the inverse of `s + t`, block triangular with the 1 x 1 and 2 x 2 diagonal
blocks of the real Schur form `s`, from its comparison matrix; `y` is a workspace.
"""
function inverse_bound(s::Matrix{Float64}, t::Matrix{Float64}, y::Vector{Float64})
    n = size(s, 1)
    @inbounds begin
        for i in 1:n
            y[i] = 1.0
        end
        bound = 0.0
        j = n
        while j >= 1
            if j > 1 && s[j, j-1] != 0.0
                a11 = s[j-1, j-1] + t[j-1, j-1]
                a12 = s[j-1, j] + t[j-1, j]
                a21 = s[j, j-1] + t[j, j-1]
                a22 = s[j, j] + t[j, j]
                idet = abs(1.0/(a11*a22 - a12*a21))
                y1, y2 = y[j-1], y[j]
                y[j-1] = idet*(abs(a22)*y1 + abs(a12)*y2)
                y[j] = idet*(abs(a21)*y1 + abs(a11)*y2)
                bound = max(bound, y[j-1], y[j])
                z1, z2 = y[j-1], y[j]
                @simd for i in 1:j-2
                    y[i] += abs(s[i, j-1] + t[i, j-1])*z1 + abs(s[i, j] + t[i, j])*z2
                end
                j -= 2
            else
                z = y[j]/abs(s[j, j] + t[j, j])
                y[j] = z
                bound = max(bound, z)
                @simd for i in 1:j-1
                    y[i] += abs(s[i, j] + t[i, j])*z
                end
                j -= 1
            end
        end
    end
    return bound
end

"""
    excludes_zero_eigenvalue(ws::DeflatedGsWs, d, e, threshold) -> Bool

Whether no ordering of the generalized Schur form of the whole pencil can have a real pair with `abs(alpha)` and `abs(beta)`
at most `threshold` (the test of [`check_zero_eigenvalues`](@ref), whose pairs depend on the ordering and on the
deflation). Such a pair is a diagonal element of at most `2*threshold` of the triangular form of `E + D`, so the norm of the
inverse of `E + D` would be at least `1/(2*threshold)`. That norm is bounded from the blocks of the deflated pencil.
"""
function excludes_zero_eigenvalue(ws::DeflatedGsWs, d::Matrix{Float64}, e::Matrix{Float64}, threshold::Float64)
    threshold < 0 && return true
    nd = ws.nd
    m = ws.n - nd
    rows, cols, dr, dc = ws.rows, ws.cols, ws.deflated_rows, ws.deflated_cols
    b22 = sqrt(m)*inverse_bound(ws.s, ws.t, ws.bound)
    y = ws.bound
    b11 = 0.0
    n21 = 0.0
    @inbounds begin
        for i in 1:nd
            x = 1.0
            for k in 1:i-1
                x += abs(d[dr[i], dc[k]] + e[dr[i], dc[k]])*y[k]
            end
            y[i] = x/abs(d[dr[i], dc[i]] + e[dr[i], dc[i]])
            b11 = max(b11, y[i])
        end
        for j in 1:nd, i in 1:m
            n21 += (d[rows[i], dc[j]] + e[rows[i], dc[j]])^2
        end
    end
    b11 *= sqrt(nd)
    zero_eigenvalue_excluded(b11, b22, n21, threshold) && return true
    # the bound from the comparison matrix grows with the size of the pencil: the inverse itself (rare)
    u = ws.s .+ ws.t
    @inbounds for j in 1:m, i in j+1:m
        (i == j + 1 && ws.s[i, j] != 0.0) || (u[i, j] = 0.0)
    end
    f = lu!(u; check = false)
    return issuccess(f) && zero_eigenvalue_excluded(b11, norm(inv(f)), n21, threshold)
end

# the norm of the inverse of [K11 0; K21 K22] from the bounds `b11` and `b22` of the inverses of its diagonal blocks and
# the squared Frobenius norm `n21` of K21 (false for NaN)
zero_eigenvalue_excluded(b11, b22, n21, threshold) = sqrt(b11^2 + b22^2 + b11^2*b22^2*n21)*2*threshold < 0.9

# (T22 M A1 - S22 M) = C2, column by column from the last one (A1 is lower triangular, S22 quasi-triangular)
function solve_unstable!(m::Matrix{Float64}, s::Matrix{Float64}, t::Matrix{Float64}, a1::Matrix{Float64},
                         qc::Matrix{Float64}, ns::Int, nd::Int)
    nf = size(m, 1)
    @inbounds for j in nd:-1:1
        for i in 1:nf
            m[i, j] = qc[ns+i, j]
        end
        for k in j+1:nd
            a = a1[k, j]
            a == 0.0 && continue
            for l in 1:nf
                x = a*m[l, k]
                @simd for i in 1:l
                    m[i, j] -= t[ns+i, ns+l]*x
                end
            end
        end
        a = a1[j, j]
        i = nf
        while i >= 1
            p = ns + i
            if i > 1 && s[p, p-1] != 0.0
                a11 = a*t[p-1, p-1] - s[p-1, p-1]
                a12 = a*t[p-1, p] - s[p-1, p]
                a21 = a*t[p, p-1] - s[p, p-1]
                a22 = a*t[p, p] - s[p, p]
                idet = 1.0/(a11*a22 - a12*a21)
                x1, x2 = m[i-1, j], m[i, j]
                y1 = idet*(a22*x1 - a12*x2)
                y2 = idet*(a11*x2 - a21*x1)
                m[i-1, j] = y1
                m[i, j] = y2
                @simd for k in 1:i-2
                    m[k, j] -= (a*t[ns+k, p-1] - s[ns+k, p-1])*y1 + (a*t[ns+k, p] - s[ns+k, p])*y2
                end
                i -= 2
            else
                y = m[i, j]/(a*t[p, p] - s[p, p])
                m[i, j] = y
                @simd for k in 1:i-1
                    m[k, j] -= (a*t[ns+k, p] - s[ns+k, p])*y
                end
                i -= 1
            end
        end
    end
    return m
end

# whether three or more eigenvalues, of the `nd` rows taken out and of the rest, are within CLUSTER_DISTANCE of the radius
function clustered_eigenvalues(ws::DeflatedGsWs, nd::Int, crit::Float64)
    count = 0
    @inbounds for i in 1:nd
        count += abs(crit - abs(ws.a1[i, i])) < CLUSTER_DISTANCE
    end
    for l in ws.schurws.eigen_values
        count += abs(crit - abs(l)) < CLUSTER_DISTANCE
    end
    return count >= 3
end

"""
    deflated_gs_solver!(ws::DeflatedGsWs, g1, g2, eigenvalues, d, e, crit, zero_threshold) -> Bool

The stable solution of `gs_solver!` (PolynomialMatrixEquations), `g1` and `g2`, from the pencil without the rows
that involve a single state variable with a stable eigenvalue, and the generalized eigenvalues of the whole pencil: those of
the rows taken out (all stable) in the order of removal, then LAPACK's for the rest, the stable ones first. `d` and
`e` are not changed.

Returns `false`, with nothing of `g1`, `g2` and `eigenvalues` to be used, when there is nothing to gain (fewer than
`MIN_DEFLATED` such rows) and whenever the outcome is anything but a clear success: a Blanchard-Kahn failure, an error of
LAPACK, a cluster of eigenvalues at the stability radius (`clustered_eigenvalues`), a pencil in which an eigenvalue could
be close to 0/0 ([`excludes_zero_eigenvalue`](@ref)), an ill-conditioned solution (norm of `g2` above
`MAX_DEFLATED_NORM_G2`; a failure of the rank condition is the extreme case). The caller then solves the whole pencil, whose
exceptions, eigenvalues and Schur vectors are the ones reported.
"""
function deflated_gs_solver!(ws::DeflatedGsWs, g1::Matrix{Float64}, g2::Matrix{Float64},
                             eigenvalues::Vector{ComplexF64}, d::Matrix{Float64}, e::Matrix{Float64},
                             crit::Float64, zero_threshold::Float64)
    ws.active = false
    n, n1 = ws.n, ws.n1
    nd = find_deflation!(ws, d, e, crit)
    m = n - nd
    ns = n1 - nd
    nf = n - n1
    (nd < MIN_DEFLATED || nf == 0 || ns == 0) && return false
    resize_deflated!(ws, nd)
    rows, cols, dr, dc = ws.rows, ws.cols, ws.deflated_rows, ws.deflated_cols
    a1, s, t, c, qc, M = ws.a1, ws.s, ws.t, ws.c, ws.qc, ws.m
    @inbounds begin
        for j in 1:m, i in 1:m
            s[i, j] = e[rows[i], cols[j]]
            t[i, j] = d[rows[i], cols[j]]
        end
        # A1 = D11 \ E11
        for j in 1:nd, i in 1:nd
            if i < j
                a1[i, j] = 0.0
                continue
            end
            x = e[dr[i], dc[j]]
            for k in j:i-1
                x -= d[dr[i], dc[k]]*a1[k, j]
            end
            a1[i, j] = x/d[dr[i], dc[i]]
        end
        # E21 - D21 A1
        for j in 1:nd
            for i in 1:m
                c[i, j] = e[rows[i], dc[j]]
            end
            for k in j:nd
                a = a1[k, j]
                a == 0.0 && continue
                for i in 1:m
                    c[i, j] -= d[rows[i], dc[k]]*a
                end
            end
        end
    end
    schurws = ws.schurws
    try
        LAPACK.gges!(schurws, 'V', 'V', s, t, select = FastLapackInterface.id, criterium = crit^2)
    catch err
        err isa LinearAlgebra.LAPACKException || rethrow()
        return false
    end
    schurws.sdim[] == ns || return false
    clustered_eigenvalues(ws, nd, crit) && return false
    excludes_zero_eigenvalue(ws, d, e, zero_threshold) || return false
    z = schurws.vsr
    st = 1:ns
    un = ns+1:m
    @views begin
        mul!(qc, schurws.vsl', c)
        solve_unstable!(M, s, t, a1, qc, ns, nd)
        # g2 = Z22' \ [M  -Z12']
        g2t = ws.g2t
        g2t[:, 1:nd] .= M
        @inbounds for j in st, i in 1:nf
            g2t[i, nd+j] = -z[j, ns+i]
        end
        f, ipiv, info = factorize!(ws.luws2, z[un, un])
        info == 0 || return false
        ldiv!(LU(f, ipiv, info)', g2t)
        sum(abs2, g2t) <= MAX_DEFLATED_NORM_G2^2 || return false     # (NaN too)
        # w' = Z11 / T11, v' = S11 / Z11, g22 = w'v'
        w, v = ws.w, ws.v
        transpose!(w, z[st, st])
        ldiv!(UpperTriangular(t[st, st])', w)
        transpose!(v, s[st, st])
        f, ipiv, info = factorize!(ws.luws1, z[st, st])
        info == 0 || return false
        ldiv!(LU(f, ipiv, info)', v)
        g22 = ws.g22
        mul!(g22, w', v')
        # g21 = w' (Q1'c + S12 M - T12 M A1) - g22 Z12 M + Z12 M A1
        q1c = qc[st, :]
        mul!(ws.ma, M, LowerTriangular(a1[1:nd, 1:nd]))
        mul!(q1c, s[st, un], M, 1.0, 1.0)
        mul!(q1c, t[st, un], ws.ma, -1.0, 1.0)
        g21 = ws.g21
        mul!(g21, w', q1c)
        z12 = z[st, un]
        mul!(ws.z12m, z12, M)
        mul!(g21, g22, ws.z12m, -1.0, 1.0)
        mul!(g21, z12, ws.ma, 1.0, 1.0)
    end
    resize!(eigenvalues, n)
    @inbounds begin
        for j in 1:nd
            for i in 1:nf
                g2[i, dc[j]] = g2t[i, j]
            end
            for i in 1:nd
                g1[dc[i], dc[j]] = a1[i, j]
            end
            for i in 1:ns
                g1[cols[i], dc[j]] = ws.g21[i, j]
            end
            eigenvalues[j] = a1[j, j]
        end
        for j in 1:ns
            for i in 1:nf
                g2[i, cols[j]] = g2t[i, nd+j]
            end
            for i in 1:nd
                g1[dc[i], cols[j]] = 0.0
            end
            for i in 1:ns
                g1[cols[i], cols[j]] = ws.g22[i, j]
            end
        end
        for i in 1:m
            eigenvalues[nd+i] = schurws.eigen_values[i]
        end
    end
    ws.active = true
    return true
end
