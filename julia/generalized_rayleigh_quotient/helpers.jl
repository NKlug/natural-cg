
struct AngleToSolution <: RecordAction
    recorded_values::Vector{Float64}
    solution
end
function AngleToSolution(solution)
    return AngleToSolution(Vector{Float64}(), solution)
end
function (r::AngleToSolution)(mp::AbstractManoptProblem, cgs::AbstractManoptSolverState, i)
    if i >= -1
        α = min(distance(get_manifold(mp), cgs.p, r.solution), distance(get_manifold(mp), cgs.p, -r.solution))
        α = max(α, 1e-20)
        push!(r.recorded_values, α)
    end
end

struct NormResidual <: RecordAction
    recorded_values::Vector{Float64}
    A
    sqrt_B_inv
    solution
end
function NormResidual(A, sqrt_B_inv, solution)
    return NormResidual(Vector{Float64}(), A, sqrt_B_inv, solution)
end
function (r::NormResidual)(mp::AbstractManoptProblem, cgs::AbstractManoptSolverState, i)
    if i >= -1
        x = r.sqrt_B_inv * cgs.p
        λ = x' * r.A * x
        e = norm(r.sqrt_B_inv' * r.A * x - λ * cgs.p)
        push!(r.recorded_values, e)
    end
end

struct DistanceToSolution <: RecordAction
    recorded_values::Vector{Float64}
    solution
end
function DistanceToSolution(solution)
    return DistanceToSolution(Vector{Float64}(), solution)
end
function (r::DistanceToSolution)(mp::AbstractManoptProblem, cgs::AbstractManoptSolverState, i)
    if i >= -1
        α = min(norm(r.solution - cgs.p), norm(r.solution + cgs.p))
        push!(r.recorded_values, α)
    end
end

struct RQError <: RecordAction
    recorded_values::Vector{Float64}
    λ_opt
end
function RQError(λ_opt)
    return RQError(Vector{Float64}(), λ_opt)
end
function (r::RQError)(mp::AbstractManoptProblem, cgs::AbstractManoptSolverState, i)
    if i >= -1
        α = max(1e-18, abs(r.λ_opt - get_cost(mp, cgs.p)))
        push!(r.recorded_values, α)
    end
end

