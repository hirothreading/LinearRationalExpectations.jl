using LinearAlgebra
using FastLapackInterface

struct LyapdWs
    AA::Matrix{Float64}
    AAtemp::Matrix{Float64}
    AA2::Matrix{Float64}
    AA2temp::Matrix{Float64}
    BB::Matrix{Float64}
    temp1::Matrix{Float64}
    XX::Vector{Float64}
    nonstationary_variables::Vector{Bool}
    nonstationary_trends::Vector{Bool}
    dgees_ws::SchurWs{Float64}
    linsolve_ws1::LUWs
    linsolve_ws2::LUWs
    function LyapdWs(n::Int)
        AA = Matrix{Float64}(undef, n, n)
        AAtemp = similar(AA, n, n)
        AA2 = similar(AA, 2*n, 2*n)
        AA2temp = similar(AA2)
        BB = similar(AA)
        temp1 = similar(AA, n, n)
        XX = similar(AA, 2*n)
        nonstationary_variables = Vector{Bool}(undef, n)
        nonstationary_trends = Vector{Bool}(undef, n)
        dgees_ws = SchurWs(AA)
        linsolve_ws1 = LUWs(n)
        linsolve_ws2 = LUWs(2*n)
        new(AA, AAtemp, AA2, AA2temp, BB, temp1, XX, nonstationary_variables,
            nonstationary_trends, dgees_ws, linsolve_ws1,
            linsolve_ws2)
    end
end

function solve_one_row!(X::AbstractMatrix{Float64},
                        A::AbstractMatrix{Float64},
                        B::AbstractMatrix{Float64},
                        n::Int, row::Int, ws::LyapdWs)
    α = A[row, row]
    vA = view(A, 1:row, 1:row)
    vAA = view(ws.AAtemp, 1:row, 1:row)
    copy!(vAA, vA)
    lmul!(α, vAA)
    vAA .-= I(row)
    #exploiting symmetry to have row vectors
    vX = view(X, 1:row, row)
    vB = view(B, 1:row, row)
    vX .= .-vB
    lu_t = LU(factorize!(ws.linsolve_ws1, vAA)...)
    ldiv!(lu_t, vX)
    j = n*(row - 1) + 1
    for i in row:n:row*n-1
        X[i] = X[j]
        j += 1
    end
end

function solve_two_rows!(X::AbstractMatrix{Float64},
                         A::AbstractMatrix{Float64},
                         B::AbstractMatrix{Float64},
                         n::Int, row::Int, ws::LyapdWs)
    @inbounds begin
        α11, α21, α12, α22 = A[(row - 1):row, (row - 1):row]
        l2 = 1
        for l1 in 1:row
            k2 = 1
            for k1 in 1:row
                ws.AA2[k2, l2] = α11*A[k1, l1]
                ws.AA2[k2  + 1, l2] = α21*A[k1, l1]
                ws.AA2[k2, l2 + 1] = α12*A[k1, l1]
                ws.AA2[k2 + 1, l2 + 1] = α22*A[k1, l1]
                k2 += 2
            end
            ws.XX[l2] = -B[row - 1, l1]
            ws.XX[l2 + 1] = -B[row, l1]
            l2 += 2
        end

        # TODO: cleanup!
        view(ws.AA2, 1:2*row, 1:2*row) .-= I(2*row)
        vAA2 =  view(ws.AA2temp, 1:2*row, 1:2*row)
        vAA2 .= view(ws.AA2, 1:2*row, 1:2*row)
        lu_t = LU(factorize!(ws.linsolve_ws2, vAA2)...)
        vXX = view(ws.XX, 1:2*row)
        ldiv!(lu_t, vXX)
        j = n*(row - 2) + 1
        m = 1
        for i in row-1:n:row*n
            X[i] = vXX[m]
            X[i + 1] = vXX[m+1]
            X[j] = X[i]
            X[j + n] = X[i+1]
            j += 1
            m += 2
        end
    end
end

"""
    extended_lyapd!(Σ, A, B, ws; criterium = 1 - 1e-6)

Solves the equation Σ - A*Σ*A' = B. The real Schur form of `A` is ordered so that eigenvalues with
modulus^2 >= `criterium` (unit roots and explosive roots) come first. The ordering uses
FastLapackInterface's preset `ed` (exterior of disk) selection, not a Julia closure: closures can't be
passed to LAPACK as C callbacks on aarch64, so FastLapackInterface refuses them there. The selected
eigenvalues (`ws.dgees_ws.sdim[]` of them) are the nonstationary trends; the rows and columns of
`Σ` of the variables that load on them (Schur vector entries above 1e-10 in absolute value) are set
to NaN.

For MATLAB Dynare's `lyapunov_symm.m` (no NaN, the unit roots dropped), see [`lyapunov_symm!`](@ref).
"""
function extended_lyapd!(Σ::StridedMatrix{Float64},
                         A::StridedMatrix{Float64},
                         B::StridedMatrix{Float64},
                         ws::LyapdWs; criterium::Float64 = 1 - 1e-6)
    n = size(A, 1)
    copy!(ws.AA, A)
    factorize!(ws.dgees_ws, 'V', ws.AA, select = FastLapackInterface.ed, criterium = criterium)
    mul!(ws.temp1, transpose(ws.dgees_ws.vs), B)
    mul!(ws.BB, ws.temp1, ws.dgees_ws.vs)

    # the trends are the eigenvalues the ordering selected (the first sdim rows of the Schur form)
    extended_lyapd_core!(Σ, ws.AA, ws.BB, ws, ws.dgees_ws.sdim[])
    mul!(ws.temp1, ws.dgees_ws.vs, Σ)
    mul!(Σ, ws.temp1, ws.dgees_ws.vs')
    
    for i = 1:n
        if ws.nonstationary_trends[i]
            for j = 1:n
                if abs(ws.dgees_ws.vs[j, i]) > 1e-10
                    ws.nonstationary_variables[j] = true
                end
            end
        end
    end
    
    for i = 1:n
        if  ws.nonstationary_variables[i]
            for j = i:n
                Σ[j, i] = NaN
                Σ[i, j] = NaN                    
            end
        else
            for j = i:n
                if  ws.nonstationary_variables[j]
                    Σ[j, i] = NaN
                    Σ[i, j] = NaN
                end
            end
        end
    end
end

"""
    lyapunov_symm!(Σ, A, B, ws; unit_root_threshold = 1 - 1e-6, complex_threshold = 1e-15) -> k

Solves `Σ = A*Σ*A' + B` (`B` symmetric) on the stationary part of `A`, as MATLAB Dynare 7.2's
`matrix_solver/lyapunov_symm.m` with `method = 0` (Bartels-Stewart on the real Schur form):

- if `A` is 1 x 1, `Σ = B/(1 - A^2)`, without unit-root test, and `k = 0`;
- otherwise the real Schur form `A = U T U'` is ordered with the `k` eigenvalues of modulus above
  `unit_root_threshold` first (MATLAB: `abs(ordeig(T)) > 2 - qz_criterium`; pass
  `unit_root_threshold = 2 - qz_criterium`), `X22 = T22 X22 T22' + U2' B U2` is solved on the
  trailing `n - k` block only, and `Σ = U2 X22 U2'`. The unit-root block is dropped, not set to NaN.

Returns `k`. The Schur vectors of the unit roots (MATLAB's second output `u`) are
`view(ws.dgees_ws.vs, :, 1:k)` until `ws` is used again ([`unit_root_schur_vectors`](@ref)).
A 2 x 2 block of the Schur form (a complex pair) is detected by `abs(T[i, i - 1]) >= complex_threshold`
(MATLAB's `lyapunov_complex_threshold`, default 1e-15).

Ported from matlab/matrix_solver/lyapunov_symm.m (Dynare 7.2, Copyright (C) 2006-2024 Dynare Team,
GPL-3); the fixed-point method (`method = 3`) is not ported.
"""
function lyapunov_symm!(Σ::AbstractMatrix{Float64},
                        A::AbstractMatrix{Float64},
                        B::AbstractMatrix{Float64},
                        ws::LyapdWs; unit_root_threshold::Float64 = 1 - 1e-6,
                        complex_threshold::Float64 = 1e-15)
    n = size(A, 1)
    if n == 1
        Σ[1, 1] = B[1, 1] / (1 - A[1, 1] * A[1, 1])
        fill!(ws.nonstationary_trends, false)
        return 0
    end
    copy!(ws.AA, A)
    # ed selects |λ|^2 >= criterium: MATLAB's |λ| > unit_root_threshold up to the equality case
    factorize!(ws.dgees_ws, 'V', ws.AA, select = FastLapackInterface.ed,
               criterium = max(unit_root_threshold, 0.0)^2)
    k = ws.dgees_ws.sdim[]
    m = n - k
    vs2 = view(ws.dgees_ws.vs, :, k + 1:n)
    B22 = transpose(vs2) * B * vs2
    T22 = ws.AA[k + 1:n, k + 1:n]
    X22 = zeros(m, m)
    m > 0 && extended_lyapd_core!(X22, T22, B22, ws, 0; complex_threshold = complex_threshold)
    mul!(Σ, vs2 * X22, transpose(vs2))
    fill!(ws.nonstationary_trends, false)
    for i in 1:k
        ws.nonstationary_trends[i] = true
    end
    return k
end

"""
    unit_root_schur_vectors(ws::LyapdWs, k) -> view

The Schur vectors of the `k` unit roots found by the last [`lyapunov_symm!`](@ref) call on `ws`
(MATLAB `lyapunov_symm`'s second output `u`; empty when `k = 0`).
"""
unit_root_schur_vectors(ws::LyapdWs, k::Int) = view(ws.dgees_ws.vs, :, 1:k)

"""
    extended_lyapd_core!(Σ, A, B, ws[, nunit]; complex_threshold = nextfloat(0.0))

Solves `Σ - A*Σ*A' = B` for `A` in real Schur form, row by row from the bottom. Without `nunit`, a
diagonal 1 x 1 block above `1 - 1e-6` or a 2 x 2 block with `a^2 + A[row, row - 1]*A[row - 1, row]`
above `1 - 2e-6` is a nonstationary trend and is skipped. With `nunit`, the first `nunit` rows are the
trends (the eigenvalues an ordered Schur decomposition put first, e.g. its `sdim`) and every other row
is solved. A 2 x 2 block is detected by `abs(A[row, row - 1]) >= complex_threshold` (default: any
nonzero entry).
"""
function extended_lyapd_core!(Σ::AbstractMatrix{Float64},
                              A::AbstractMatrix{Float64},
                              B::AbstractMatrix{Float64},
                              ws::LyapdWs, nunit::Union{Int, Nothing} = nothing;
                              complex_threshold::Float64 = nextfloat(0.0))
    fill!(Σ, 0.0)
    fill!(ws.nonstationary_trends, false)
    fill!(ws.nonstationary_variables, false)
    n = size(A, 1)
    row = n
    while row >= 1
        if row == 1 || abs(A[row, row - 1]) < complex_threshold
            if nunit === nothing ? A[row, row] > 1 - 1e-6 : row <= nunit
                ws.nonstationary_trends[row] = true
            else 
                solve_one_row!(Σ, A, B, n, row, ws)
                vB = view(B, 1:row - 1, 1:row - 1)
                vtemp = view(ws.temp1, 1:row - 1, 1)
                vΣ = view(Σ, 1:row -1 , row)
                vA = view(A, 1:row - 1, 1:row - 1)
                mul!(vtemp, vA, vΣ)
                vA = view(A, 1:row - 1, row)
                mul!(vB, vtemp, vA', 1.0, 1.0)
                vΣ = view(Σ, 1:row, row)
                vA = view(A, 1:row - 1, 1:row)
                mul!(vtemp, vA, vΣ)
                vA = view(A, 1:row - 1, row)
                vB .= vB .+ vA.*vtemp'
            end
            row -= 1
        else
            a = A[row, row]
            if nunit === nothing ? a*a + A[row, row - 1]*A[row - 1, row] > 1 - 2e-6 : row <= nunit
                ws.nonstationary_trends[row] = true
                ws.nonstationary_trends[row - 1] = true
            else 
                solve_two_rows!(Σ, A, B, n, row, ws)
                vB = view(B, 1:row - 2, 1:row - 2)
                vtemp = view(ws.temp1, 1:row - 2, 1:2)
                vΣ = view(Σ, 1:row - 2, row - 1:row)
                vA = view(A, 1:row - 2, 1:row - 2)
                mul!(vtemp, vA, vΣ)
                vA = view(A, 1:row - 2, row - 1:row)
                mul!(vB, vtemp, vA', 1.0, 1.0)
                vΣ = view(Σ, 1:row, row - 1:row)
                vA = view(A, 1:row - 2, 1:row)
                mul!(vtemp, vA, vΣ)
                vA = view(A, 1:row - 2, row - 1:row)
                mul!(vB, vA, vtemp', 1.0, 1.0)
            end
            row -= 2
        end
    end
end
                                 
function is_stationary(ws::LyapdWs)
    return !any(ws.nonstationary_trends)
end
