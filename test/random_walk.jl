using StochasticAD
using Test
using Statistics
using ForwardDiff: derivative

include("../tutorials/random_walk/core.jl")
using .RandomWalkCore: n, p
using .RandomWalkCore: fX, get_dfX

@testset "Check unbiasedness" begin
    # The per-sample standard deviation of the estimate, measured empirically, is ≈ 3.42:
    # with 200_000 samples, rtol = 5e-3 is ≈ 4.9 standard errors of the mean.
    nsamples = 200_000
    fX_deriv = derivative(p -> get_dfX(p, n), p)
    fX_deriv_estimate = mean(derivative_estimate(fX, p) for i in 1:nsamples)
    @test isapprox(fX_deriv, fX_deriv_estimate; rtol = 5e-3)
end
