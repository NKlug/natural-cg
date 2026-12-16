import Manopt: DirectionUpdateRuleStorage, ManifoldDefaultsFactory, PointStorageKey, VectorStorageKey


function (u::DirectionUpdateRuleStorage{SteepestDescentCoefficientRule})(
        ::DefaultManoptProblem, ::CustomConjugateGradientDescentState, i
    )
    return 0.0
end

function SteepestDescentCoefficient()
    return ManifoldDefaultsFactory(
        Manopt.SteepestDescentCoefficientRule; requires_manifold = false
    )
end

function (u::DirectionUpdateRuleStorage{FletcherReevesCoefficientRule})(
    amp::AbstractManoptProblem, cgs::CustomConjugateGradientDescentState, i
)
    M = get_manifold(amp)
    if !has_storage(u.storage, PointStorageKey(:Iterate)) ||
       !has_storage(u.storage, VectorStorageKey(:Gradient))
        update_storage!(u.storage, amp, cgs) # if not given store current as old
    end
    p_old = get_storage(u.storage, PointStorageKey(:Iterate))
    X_old = get_storage(u.storage, VectorStorageKey(:Gradient))
    nominator = get_differential(amp, cgs.p, cgs.X; gradient=cgs.X, evaluated=true)
    denominator = get_differential(amp, p_old, X_old; gradient=X_old, evaluated=true)
    coeff = nominator / denominator
    update_storage!(u.storage, amp, cgs)
    return coeff
end

function (u::DirectionUpdateRuleStorage{<:PolakRibiereCoefficientRule})(
    amp::AbstractManoptProblem, cgs::CustomConjugateGradientDescentState, i
)
    M = get_manifold(amp)
    if !has_storage(u.storage, PointStorageKey(:Iterate)) ||
       !has_storage(u.storage, VectorStorageKey(:Gradient))
        update_storage!(u.storage, amp, cgs) # if not given store current as old
    end
    p_old = get_storage(u.storage, PointStorageKey(:Iterate))
    X_old = get_storage(u.storage, VectorStorageKey(:Gradient))

    gradienttr = vector_transport_to(
        M, p_old, X_old, cgs.p, u.coefficient.vector_transport_method
    )
    ν = cgs.X - gradienttr

    nominator = get_differential(amp, cgs.p, ν; gradient=cgs.X, evaluated=true)
    denominator = get_differential(amp, p_old, X_old; gradient=X_old, evaluated=true)
    β = nominator / denominator

    update_storage!(u.storage, amp, cgs)
    return max(zero(β), β)
end
function show(io::IO, u::PolakRibiereCoefficientRule)
    return print(
        io,
        "Manopt.PolakRibiereCoefficientRule(; vector_transport_method=$(u.vector_transport_method))",
    )
end

function (hc::HybridCoefficientRule)(
        amp::AbstractManoptProblem, cgs::CustomConjugateGradientDescentState, i; kwargs...
    )
    βs = [c(amp, cgs, i) for c in hc.coefficients]
    β_lower_bound = hc.lower_bound(amp, cgs, i)
    return max(hc.lower_bound_scale * β_lower_bound, min(βs...))
end
function (u::DirectionUpdateRuleStorage{<:HybridCoefficientRule})(
        amp::AbstractManoptProblem, cgs::CustomConjugateGradientDescentState, i
    )
    return u.coefficient(amp, cgs, i)
end
