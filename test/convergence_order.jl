# The error of the Strang splitting should fall as dt^2. The order is estimated from
# the differences between solutions obtained with successively halved time steps.
@testset "Second-order convergence" begin
    L = 20.0
    N = 64
    rs = StepRangeLen(0, L / N, N)
    u0 = (ComplexF64[exp(-(x - L / 2)^2 / 4) / 2 for x in rs],)
    param = (; δ=0.5, γ=0.2, g=1.0, L)

    dispersion(ks, param) = sum(abs2, ks) / 2 - param.δ - im * param.γ / 2
    nonlinearity(u, param) = param.g * abs2(u[1])
    # Time-dependent, so that the times at which the pump is evaluated are also tested
    pump(r, param, t) = exp(-sum(abs2, r .- param.L / 2) / 16) * (1 + sin(t) / 2)

    vector_nonlinearity(u, param) = SVector(nonlinearity(u, param))
    vector_pump(r, param, t) = SVector(pump(r, param, t))

    function convergence_orders(; kwargs...)
        prob = GrossPitaevskiiProblem(u0, (L,); dispersion, param, kwargs...)
        sols = map(0:4) do j
            solve(prob, StrangSplitting(), (0.0, 2.0);
                dt=0.05 / 2^j, nsaves=1, save_start=false, show_progress=false)[2][1]
        end
        errors = [norm(sols[j] - sols[j+1]) for j in 1:4]
        log2.(errors[1:end-1] ./ errors[2:end])
    end

    @testset "Nonlinearity and losses" begin
        @test all(≈(2; atol=0.05), convergence_orders(; nonlinearity))
    end

    @testset "Pump and losses" begin
        @test all(≈(2; atol=0.05), convergence_orders(; pump))
    end

    # The pump changes the density while the nonlinear phase is being accumulated
    @testset "Nonlinearity, pump and losses" begin
        @test all(≈(2; atol=0.05), convergence_orders(; nonlinearity, pump))
        @test all(≈(2; atol=0.05), convergence_orders(;
            nonlinearity=vector_nonlinearity, pump=vector_pump))
    end
end
