mutable struct StopWhenRelativeRootCostChangeLess{F} <: StoppingCriterion
    threshold::F
    last_cost::F
    at_iteration::Int
    function StopWhenRelativeRootCostChangeLess(ε::F) where {F<:Real}
        return new{F}(ε, zero(ε), -1)
    end
end
function (c::StopWhenRelativeRootCostChangeLess)(
    p::AbstractManoptProblem, s::AbstractManoptSolverState, k::Int
)
    if k == 0 # reset on init
        c.at_iteration = -1
    end
    cost = get_cost(p, get_iterate(s))
    if abs(sqrt(c.last_cost) - sqrt(cost)) / sqrt(cost) < c.threshold
        c.at_iteration = k
        return true
    end
    c.last_cost = cost
    return false
end
function Manopt.get_reason(c::StopWhenRelativeRootCostChangeLess)
    if (c.at_iteration >= 0)
        return "The algorithm's relative change in cost reached a cost function value less than the threshold ($(c.threshold)).\n"
    end
    return ""
end
function Manopt.status_summary(c::StopWhenRelativeRootCostChangeLess)
    has_stopped = (c.at_iteration >= 0)
    s = has_stopped ? "reached" : "not reached"
    return "f(x) < $(c.threshold):\t$s"
end
function show(io::IO, c::StopWhenRelativeRootCostChangeLess)
    return print(io, "StopWhenRelativeCostChangeLess($(c.threshold))\n    $(status_summary(c))")
end

mutable struct StopWhenRelativeResidualLess{F} <: StoppingCriterion
    threshold::F
    norm_target::F
    at_iteration::Int
    function StopWhenRelativeResidualLess(threshold::F, norm_target::F) where {F<:Real}
        return new{F}(threshold, norm_target, -1)
    end
end
function (c::StopWhenRelativeResidualLess)(
    p::AbstractManoptProblem, s::AbstractManoptSolverState, k::Int
)
    if k == 0 # reset on init
        c.at_iteration = -1
    end
    cost = get_cost(p, get_iterate(s))
    if sqrt(2 * cost) / c.norm_target < c.threshold
        c.at_iteration = k
        return true
    end
    return false
end
function Manopt.get_reason(c::StopWhenRelativeResidualLess)
    if (c.at_iteration >= 0)
        return "The algorithm's relative residual reached value less than the threshold ($(c.threshold)).\n"
    end
    return ""
end
function Manopt.status_summary(c::StopWhenRelativeResidualLess)
    has_stopped = (c.at_iteration >= 0)
    s = has_stopped ? "reached" : "not reached"
    return "|| P_Ω(x - target) || / ||target|| < $(c.threshold):\t$s"
end
function show(io::IO, c::StopWhenRelativeResidualLess)
    return print(io, "StopWhenRelativeResidualLess($(c.threshold))\n    $(status_summary(c))")
end