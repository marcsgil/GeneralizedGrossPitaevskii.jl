struct AdditiveIdentity end
const additiveIdentity = AdditiveIdentity()
(::AdditiveIdentity)(args...) = additiveIdentity

struct MultiplicativeIdentity end
const multiplicativeIdentity = MultiplicativeIdentity()
(::MultiplicativeIdentity)(args...) = multiplicativeIdentity

_mul(x, y) = x * y
_mul(x::AbstractVector, y::AbstractVector) = x .* y
_mul(::MultiplicativeIdentity, y) = y
_mul(x, ::MultiplicativeIdentity) = x
_mul(::MultiplicativeIdentity, ::MultiplicativeIdentity) = multiplicativeIdentity
_mul(x, ::AdditiveIdentity) = additiveIdentity
_mul(::AdditiveIdentity, y) = additiveIdentity
_mul(::AdditiveIdentity, ::AdditiveIdentity) = additiveIdentity
_mul(x, args...) = _mul(x, _mul(args...))

_add(x, y) = x .+ y
_add(::AdditiveIdentity, y) = y
_add(x, ::AdditiveIdentity) = x
_add(::AdditiveIdentity, ::AdditiveIdentity) = additiveIdentity
_add(x, args...) = _add(x, _add(args...))

_cis(x) = cis(x)
_cis(x::AbstractVector) = cis.(x)
_cis(::AdditiveIdentity) = multiplicativeIdentity

_getindex(A, K) = A[K[1:ndims(A)]...]
_getindex(::T, K) where {T<:Union{AdditiveIdentity,MultiplicativeIdentity}} = T()

build_field_at(::T, K) where {T<:Union{AdditiveIdentity,MultiplicativeIdentity}} = T()
function build_field_at(ξ, K)
    SVector(map(ξ) do x
        _getindex(x, K)
    end)
end

@kernel function muladd_kernel!(dest::NTuple{N}, exp_δt, F_next, F_now, δt, nonlinearity, noise_func, ξ, param, grid) where {N}
    K = @index(Global, NTuple)

    fields = build_field_at(dest, K)
    point = ntuple(m -> grid[m][K[m]], length(grid))
    noise = _mul(-im * √δt, noise_func(fields, point, param), build_field_at(ξ, K))

    Fδt_next_val = _mul(δt / 2, _getindex(F_next, K))
    Fδt_now_val = _mul(δt / 2, _getindex(F_now, K))

    # The nonlinearity must be evaluated after half of the pump has been added. This estimates
    # the density at the middle of the step, which is required for second-order accuracy.
    pumped_fields = _add(fields, Fδt_now_val)
    exp_δt_val = _mul(_cis(_mul(-δt, nonlinearity(pumped_fields, param))), _getindex(exp_δt, K))

    result = _add(_mul(exp_δt_val, pumped_fields), Fδt_next_val)
    result = _add(result, noise)

    for (n, field) ∈ enumerate(dest)
        field[K...] = result[n]
    end
end
