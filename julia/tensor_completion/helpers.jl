
struct PrintResidualAction <: DebugAction
    target_norm
    print_every
end
function (p::PrintResidualAction)(mp, cgs, k)
    if k % p.print_every == 0
        res = sqrt(2 * Manopt.get_cost_function(get_objective(mp))(get_manifold(mp), cgs.p)) / p.target_norm
        @printf("Rel. Residual %.11f |", res)
    end
    return nothing
end


struct RecordTestResidual <: RecordAction
    recorded_values::Vector{Float64}
    test_error::TensorCompletionError
    norm_test_values
end
function RecordTestResidual(M::AbstractManifold, test_values::Vector{Float64}, test_mask::NTuple{3,Vector{Int64}})
    tcs = TensorCompletionStorage(M, test_values, test_mask)
    test_error = TensorCompletionError(tcs)
    return RecordTestResidual(Vector{Float64}(), test_error, norm(test_values))
end
function (r::RecordTestResidual)(mp::AbstractManoptProblem, cgs::AbstractManoptSolverState, i)
    if i ≥ -1
        if i == -1
            empty!(r.recorded_values)
        end
        push!(r.recorded_values, sqrt(2 * r.test_error(get_manifold(mp), cgs.p)) / r.norm_test_values)
    end
end
