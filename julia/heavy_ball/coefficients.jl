mutable struct HeavyBallGradientClippingCoefficientRule <: Manopt.DirectionUpdateRule
    τ
    γ
    prev_α
end

Manopt.update_rule_storage_points(::HeavyBallGradientClippingCoefficientRule) = Tuple{}
Manopt.update_rule_storage_vectors(::HeavyBallGradientClippingCoefficientRule) = Tuple{}

function (u::DirectionUpdateRuleStorage{HeavyBallGradientClippingCoefficientRule})(
    amp::AbstractManoptProblem, cgs::HeavyBallDescentState, prev_stepsize, i
)   
    norm_tX = norm(get_manifold(amp), get_iterate(cgs), cgs.tX)
    α = min( 1 / norm_tX, u.coefficient.τ)
    if i < 1
        β = u.coefficient.γ
    else
        # β = u.coefficient.γ * sqrt(α / u.coefficient.prev_α) * prev_stepsize
        β = u.coefficient.γ * sqrt(α / u.coefficient.prev_α)
    end
    u.coefficient.prev_α = α
    return α, β
end

function show(io::IO, ::HeavyBallGradientClippingCoefficientRule)
    return print(io, "Manopt.HeavyBallGradientClippingCoefficientRule()")
end

function HeavyBallGradientClippingCoefficient(τ, γ)
    return ManifoldDefaultsFactory(
        HeavyBallGradientClippingCoefficientRule, τ, γ, 1.; requires_manifold=false
    )
end