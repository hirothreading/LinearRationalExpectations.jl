using LinearRationalExpectations
using LinearAlgebra
using Random
using Test

const LRE = LinearRationalExpectations
include("linear_rational_expectations_test.jl")
include("qz_zero_test.jl")
include("matlab_pencil_test.jl")
include("deflation_test.jl")
include("static_not_current_test.jl")
include("extended_lyapunov_test.jl")
include("variance_test.jl")
