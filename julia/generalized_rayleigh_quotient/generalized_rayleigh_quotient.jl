using Revise
using Infiltrator
using LinearAlgebra
using LinearMaps
using Manopt
import Manopt: AbstractInitialLinesearchGuess
using Manifolds
using IterativeSolvers

struct RayleighQuotientError
    A::Matrix{Float64}
    sqrt_B_inv::Matrix{Float64}
end

function (rqe::RayleighQuotientError)(M, p)
    x = rqe.sqrt_B_inv * p
    return x' * rqe.A * x
end

struct RayleighQuotientGradient
    A::Matrix{Float64}
    sqrt_B_inv::Matrix{Float64}
end

function (rqg::RayleighQuotientGradient)(M, X, p)
    # Euclidean gradient
    v = 2 * rqg.sqrt_B_inv * rqg.A * rqg.sqrt_B_inv * p
    # project onto the tangent space at p
    X .= v
    X .-= p * dot(p, v)
    return X
end

struct LowRankParametrizationTransform
    B_inv::Matrix{Float64}
    function LowRankParametrizationTransform(sqrt_B_inv::Matrix{Float64})
        return new(sqrt_B_inv' * sqrt_B_inv)
    end
end

function (lrpt::LowRankParametrizationTransform)(M, Y, p1, p2, X)
    Y .= (I - p1 * p1') * lrpt.B_inv * (I - p2 * p2') * X
    return Y
end

function to_vector(::Sphere, p)
    return copy(p)
end

function to_vector!(::Sphere, v, p)
    return copyto!(v, p)
end

function from_vector!(::Sphere, p, v)
    return copyto!(p, v)
end

function representation_size(M::Sphere)
    return Manifolds.representation_size(M)[1]
end

function ManifoldsBase.retract_project_fused!(M::AbstractSphere, q, p, X, t::Number)
    q .= p .+ t .* X
    return project!(M, q, q)
end

struct RayleighQuotientArmijoInitialGuess
    A
    B
end

function (ig::RayleighQuotientArmijoInitialGuess)(::AbstractManoptProblem, cgs, k, last_stepsize, η)
    return - (η' * ig.B' * ig.A * ig.B * cgs.p) / (η' * ig.B' * ig.A * ig.B * η)
end


mutable struct StopWhenAngleLess{F} <: StoppingCriterion
    threshold::F
    solution
    at_iteration::Int
    function StopWhenAngleLess(threshold::F, solution) where {F<:Real}
        return new{F}(threshold, solution, -1)
    end
end
function (c::StopWhenAngleLess)(
    mp::AbstractManoptProblem, s::AbstractManoptSolverState, k::Int
)
    if k == 0 # reset on init
        c.at_iteration = -1
    end
    M = get_manifold(mp)
    angle = min(distance(M, s.p, c.solution), distance(M, s.p, -c.solution))
    if angle < c.threshold
        c.at_iteration = k
        return true
    end
    return false
end
function Manopt.get_reason(c::StopWhenAngleLess)
    if (c.at_iteration >= 0)
        return "The angle to the solution reached a value less than the threshold ($(c.threshold)).\n"
    end
    return ""
end
function Manopt.status_summary(c::StopWhenAngleLess)
    has_stopped = (c.at_iteration >= 0)
    s = has_stopped ? "reached" : "not reached"
    return "acos(p, solution) < $(c.threshold):\t$s"
end
function show(io::IO, c::StopWhenAngleLess)
    return print(io, "StopWhenAngleLess($(c.threshold))\n    $(status_summary(c))")
end