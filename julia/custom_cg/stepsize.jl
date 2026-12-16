mutable struct GradientClippingStepsizeWithWarmup{R <: Real} <: Stepsize
    min_stepsize::R
    warmup_iterations::Int
end
function GradientClippingStepsizeWithWarmup(
        ::AbstractManifold, min_stepsize::R, warmup_iterations::Int
    ) where {R <: Real}
    return GradientClippingStepsizeWithWarmup{R}(min_stepsize, warmup_iterations)
end
function (cs::GradientClippingStepsizeWithWarmup)(
        amp::AbstractManoptProblem,
        ams::AbstractManoptSolverState,
        k::Any,
        args...;
        kwargs...,
    )
    norm_gradient = norm(get_manifold(amp), get_iterate(ams), ams.δ)

    s_min = 1e-3
    s_max = 1
    M = cs.warmup_iterations
    scaling = k ≥ M ? 1. : s_min + (s_max - s_min) / M * k
    return scaling * min( 1 / norm_gradient, cs.min_stepsize)
end

get_initial_stepsize(s::GradientClippingStepsizeWithWarmup) = s.min_stepsize

function show(io::IO, cs::GradientClippingStepsizeWithWarmup)
    return print(io, "GradientClipping($(cs.length); type=:$(cs.type))")
end

mutable struct HeavyBallGradientClippingStepsize{R <: Real} <: Stepsize
    min_stepsize::R
    warmup_iterations::Int
end

function HeavyBallGradientClippingStepsize(
        ::AbstractManifold, min_stepsize::R, warmup_iterations::Int
    ) where {R <: Real}
    return HeavyBallGradientClippingStepsize{R}(min_stepsize, warmup_iterations)
end

function (cs::HeavyBallGradientClippingStepsize)(
        amp::AbstractManoptProblem,
        ams::AbstractManoptSolverState,
        k::Any,
        args...;
        kwargs...,
    )
    norm_gradient = norm(get_manifold(amp), get_iterate(ams), ams.tX)

    s_min = 1e-3
    s_max = 1
    M = cs.warmup_iterations
    scaling = k ≥ M ? 1. : s_min + (s_max - s_min) / M * k
    return scaling * min( 1 / norm_gradient, cs.min_stepsize)
end

get_initial_stepsize(s::HeavyBallGradientClippingStepsize) = s.min_stepsize

function show(io::IO, cs::HeavyBallGradientClippingStepsize)
    return print(io, "HeavyBallGradientClippingStepsize($(cs.length); type=:$(cs.type))")
end