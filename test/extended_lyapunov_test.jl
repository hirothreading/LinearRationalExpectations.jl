using LinearAlgebra
using Random
using Test
Random.seed!(123)
n = 5
Xorig = randn(n, n)
A = UpperTriangular(rand(n, n))
B = randn(n, n)
B = B'*B
ws = LyapdWs(n)
for row = 1:n
    X = copy(Xorig)
    LinearRationalExpectations.solve_one_row!(X, A, B, n, row, ws)
    @test X[row, 1:row] ≈ -(A[row, row]*A[1:row, 1:row] - I(row))\B[row, 1:row]
    @test X[1:row, row] == X[row, 1:row]
end

n = 5
Xorig = randn(n, n)
A = zeros(n, n) .+ UpperTriangular(rand(n, n))
B = randn(n, n)
B = B'*B
ws = LyapdWs(n)
for row = 2:n
    A[row, row - 1] = 0.5
    X = copy(Xorig)
    Borig = copy(B)
    LinearRationalExpectations.solve_two_rows!(X, A, B, n, row, ws)
    @test B == Borig
    @test ws.AA2[1:2*row, 1:2*row] == kron(A[1:row, 1:row], A[(row - 1):row, (row - 1):row]) - I
    @test vec(X[(row-1):row, 1:row]) ≈ -(kron(A[1:row, 1:row], A[(row - 1):row, (row - 1):row]) - I(2*row))\vec(B[(row-1):row, 1:row])
    @test X[1:row, row-1] == X[row-1, 1:row]
    @test X[1:row, row] == X[row, 1:row]
    A[row, row - 1] = 0
end

for i = 1:100
    s = Int(floor(1000*rand()))
    Random.seed!(s)
    local n = 5
    X1 = randn(n, n)
    X = X1'*X1
    local A = randn(n, n)
    F = eigen(A)
    if maximum(abs.(F.values)) > 1.0
        continue
    end
    local B = X - A*X*A'
    local ws = LyapdWs(n)
    Σ = similar(X)
    extended_lyapd!(Σ, A, B, ws)
    @test Σ ≈ X
end

# with unit roots
for i = 1:100
    s = Int(floor(1000*rand()))
    Random.seed!(s)
    local n = 2
    X1 = randn(n, n)
    X = X1'*X1
    local A = randn(n, n)
    F = eigen(A)
    eigenvalues = diagm(rand(n))
    local A = real(F.vectors*eigenvalues*inv(F.vectors))
    m = 2
    AA = vcat(hcat([ 1.0 -0.5 0; 0 1.0 0], randn(m, n)),
              [1 -1 0 0 0],
              hcat(zeros(n, m+1), A))
    if abs(det(AA))  < 1e-12
        continue
    end
    local B = X - A*X*A'
    BB = vcat(hcat(I(m), zeros(m, n+1)),
              [0 0 0.2 0 0],
              hcat(zeros(n, m+1), B))

    local ws = LyapdWs(n + m + 1)
    Σ = Matrix{Float64}(undef, n+m+1, n+m+1)
    extended_lyapd!(Σ, AA, BB, ws)
    @test Σ[m + 1 .+ (1:n), m + 1 .+ (1:n)] ≈ X
end

# The loops above rarely or never reach extended_lyapd! (random 5x5 matrices are almost
# never stable, and det(AA) is always 0 in the unit-root loop). These cases call it for
# certain, and also check that it runs on aarch64 (no closure passed to gees!).
@testset "extended_lyapd! (stable and unit root)" begin
    Random.seed!(20261219)
    for i = 1:50
        local n = 6
        local A = randn(n, n)
        A ./= 1.1 * maximum(abs.(eigvals(A)))    # spectral radius 1/1.1
        X1 = randn(n, n)
        local B = X1' * X1
        local ws = LyapdWs(n)
        Σ = similar(A)
        extended_lyapd!(Σ, A, B, ws)
        @test is_stationary(ws)
        @test vec(Σ) ≈ (I(n^2) - kron(A, A)) \ vec(B)
        @test Σ ≈ A * Σ * A' + B
    end

    # variable 3 is a random walk; variables 1 and 2 are stationary (complex pair 0.4 ± 0.1i)
    # and don't depend on it. Without reordering, LAPACK leaves the unit root last for this
    # matrix, so these tests fail unless the Schur form is reordered (unit root first).
    local A = [0.5 0.1 0.0; -0.2 0.3 0.0; 0.0 0.0 1.0]
    local B = [1.0 0.2 0.0; 0.2 1.0 0.3; 0.0 0.3 1.0]
    local ws = LyapdWs(3)
    Σ = similar(A)
    extended_lyapd!(Σ, A, B, ws)
    @test ws.dgees_ws.sdim[] == 1                 # one eigenvalue selected
    @test ws.AA[1, 1] ≈ 1.0                       # unit root ordered first
    @test !is_stationary(ws)
    @test all(isnan, Σ[3, :]) && all(isnan, Σ[:, 3])
    As = A[1:2, 1:2]
    @test vec(Σ[1:2, 1:2]) ≈ (I(4) - kron(As, As)) \ vec(B[1:2, 1:2])
end

# lyapunov_symm! (MATLAB Dynare 7.2's lyapunov_symm.m): the unit roots (modulus above the threshold) are
# dropped, Σ = U2 X22 U2' is finite; extended_lyapd_core! with the ordering's count of unit roots
@testset "lyapunov_symm! (MATLAB's lyapunov_symm)" begin
    Random.seed!(20261223)
    # stationary: the same as extended_lyapd!
    for i = 1:20
        local n = 5
        local A = randn(n, n)
        A ./= 1.2 * maximum(abs.(eigvals(A)))
        X1 = randn(n, n)
        local B = X1' * X1
        local ws = LyapdWs(n)
        Σ = similar(A)
        @test lyapunov_symm!(Σ, A, B, ws) == 0
        @test vec(Σ) ≈ (I(n^2) - kron(A, A)) \ vec(B)
        @test size(unit_root_schur_vectors(ws, 0)) == (n, 0)
    end
    # a random walk, a root at -1, a complex pair on the unit circle, a root at 1 - 7.5e-7
    θ = pi / 3
    for (name, U) in (("1", fill(1.0, 1, 1)), ("-1", fill(-1.0, 1, 1)), ("1 - 7.5e-7", fill(1 - 7.5e-7, 1, 1)),
                      ("exp(±iπ/3)", [cos(θ) sin(θ); -sin(θ) cos(θ)]))
        k = size(U, 1)
        S = [0.5 0.2 0.0; -0.1 0.4 0.1; 0.0 0.0 -0.3]       # stationary block
        T = [U randn(k, 3); zeros(3, k) S]
        Q = Matrix(qr(randn(k + 3, k + 3)).Q)
        local A = Q * T * Q'
        X1 = randn(k + 3, k + 3)
        local B = X1' * X1
        local ws = LyapdWs(k + 3)
        Σ = similar(A)
        @test lyapunov_symm!(Σ, A, B, ws) == k
        u = Matrix(unit_root_schur_vectors(ws, k))
        @test u * u' ≈ Q[:, 1:k] * Q[:, 1:k]'                   # the unit-root invariant subspace
        U2 = ws.dgees_ws.vs[:, k + 1:end]
        T22 = U2' * A * U2
        X22 = reshape((I(9) - kron(T22, T22)) \ vec(U2' * B * U2), 3, 3)
        @test Σ ≈ U2 * X22 * U2'
        @test all(isfinite, Σ)
        # extended_lyapd! (radius sqrt(1 - 1e-6) = 1 - 5e-7): the trends are the roots the ordering
        # selected (a root at -1 used to reach the row solver: a singular system)
        Σe = similar(A)
        extended_lyapd!(Σe, A, B, ws)
        @test count(ws.nonstationary_trends) == (name == "1 - 7.5e-7" ? 0 : k)
        keep = .!ws.nonstationary_variables
        @test all(isfinite, Σe[keep, keep])
    end
    # the threshold is a modulus: 1 - 7.5e-7 is stationary for 1 - 5e-7, a unit root for 1 - 1e-6
    local A = [1 - 7.5e-7 0.1; 0.0 0.5]
    local B = [1.0 0.0; 0.0 1.0]
    local ws = LyapdWs(2)
    Σ = similar(A)
    @test lyapunov_symm!(Σ, A, B, ws; unit_root_threshold = 1 - 1e-6) == 1
    @test lyapunov_symm!(Σ, A, B, ws; unit_root_threshold = 1 - 5e-7) == 0
    @test vec(Σ) ≈ (I(4) - kron(A, A)) \ vec(B)
    # MATLAB's scalar case: B/(1 - A^2), no unit-root test
    local ws = LyapdWs(1)
    Σ = zeros(1, 1)
    @test lyapunov_symm!(Σ, fill(0.5, 1, 1), fill(3.0, 1, 1), ws) == 0 && Σ[1, 1] ≈ 4.0
    @test lyapunov_symm!(Σ, fill(1.0, 1, 1), fill(3.0, 1, 1), ws) == 0 && Σ[1, 1] == Inf
end
