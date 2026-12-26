module LinearRationalExpectations

include("linear_rational_expectations.jl")
export LinearRationalExpectationsWs,
    LinearRationalExpectationsResults, first_order_solver!,
    LinearRationalExpectationsOptions, CyclicReductionOptions,
    GeneralizedSchurOptions, QZZeroEigenvalueException

__init__() = (DEFLATION[] = get(ENV, "LRE_DEFLATION", "1") != "0"; nothing)

include("extended_lyapunov.jl")
export LyapdWs, extended_lyapd!, extended_lyapd_core!, is_stationary, lyapunov_symm!,
    unit_root_schur_vectors

include("variance.jl")
export VarianceWs, compute_variance!, correlation, variance_decomposition,
    variance_decomposition!, autocovariance!, autocorrelation!

end    
