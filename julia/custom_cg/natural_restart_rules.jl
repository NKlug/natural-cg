import Manopt: AbstractRestartCondition


struct NaturalRestartOnNonSufficientOrthogonality{F<:Real} <: AbstractRestartCondition
    parametrization_transform!
    κ::F
    _tngrad
end
function NaturalRestartOnNonSufficientOrthogonality(M::AbstractManifold, parametrization_transform!, κ::F) where {F <: Real}
    _tngrad = rand(M, vector_at=rand(M))
    return NaturalRestartOnNonSufficientOrthogonality(parametrization_transform!, κ, _tngrad)
end
function (corr::NaturalRestartOnNonSufficientOrthogonality)(
    amp::AbstractManoptProblem, cgs::CustomConjugateGradientDescentState, k
)
    M = get_manifold(amp)
    _tngrad = corr.parametrization_transform!(M, corr._tngrad, cgs.p, cgs.p_old, cgs.tX_old)
    return (
        get_differential(amp, cgs.p, _tngrad; gradient=cgs.tX, evaluated=true) 
        / get_differential(amp, cgs.p, cgs.tX; gradient=cgs.X, evaluated=true)
        >=
        corr.κ
    )
end

struct NaturalRestartOnNonSufficientAngle{F<:Real} <: AbstractRestartCondition
    κ::F
end
function (corr::NaturalRestartOnNonSufficientAngle)(
    amp::AbstractManoptProblem, cgs::CustomConjugateGradientDescentState, k
)   
    num = get_differential(amp, cgs.p, cgs.δ; gradient=cgs.X, evaluated=true)
    den = sqrt(get_differential(amp, cgs.p, cgs.tX; gradient=cgs.X, evaluated=true) * get_differential(amp, cgs.p, cgs.δ_old; gradient=cgs.δ, evaluated=true))
    cos_angle = -num / den
    return cos_angle ≤ corr.κ
end


struct NaturalRestartOnNonSufficientDescent <: Manopt.AbstractRestartCondition 
    κ::Number
end

function (corr::NaturalRestartOnNonSufficientDescent)(
        amp::AbstractManoptProblem, cgs::CustomConjugateGradientDescentState, k
    )
    numerator = get_differential(amp, cgs.p, cgs.δ; gradient = cgs.X, evaluated = true)
    denominator = get_differential(amp, cgs.p, cgs.tX; gradient = cgs.X, evaluated = true)
    return numerator ≥ -corr.κ * denominator
end
