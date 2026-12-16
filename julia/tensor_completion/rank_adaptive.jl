function increase_ranks(key, M_new::Tucker{𝔽,T1,D}, p::TuckerPoint{T,D}) where {𝔽,T1,T,D}
    dims, ranks = Manifolds.get_parameter(M_new.size)
    ranks_old = size(p.hosvd.core)

    # core
    core = 1e-5 .* ones(ranks)
    indices = ntuple(i -> Base.OneTo(ranks_old[i]), ndims(p.hosvd.core))
    core[indices...] .= p.hosvd.core

    # factors
    U = Array{Matrix{T}}(undef, D)
    for i in 1:D
        U[i] = rand(key, dims[i], ranks[i])
        U[i][:, 1:ranks_old[i]] .= p.hosvd.U[i]
    end

    return TuckerPoint(core, U...)
end

function increase_ranks(key, M_new::TuckerParameters{D}, p::TuckerParameterPoint{T,D}) where {T,D}
    dims, ranks = M_new.size, M_new.ranks
    ranks_old = size(p.core)

    # core
    core = 1e-5 .* ones(ranks)
    indices = ntuple(i -> Base.OneTo(ranks_old[i]), ndims(p.core))
    core[indices...] .= p.core

    # factors
    U = Array{Matrix{T}}(undef, D)
    for i in 1:D
        U[i] = rand(key, dims[i], ranks[i])
        U[i][:, 1:ranks_old[i]] .= p.U[i]
    end
    U = ntuple(i -> U[i], D)

    p = TuckerParameterPoint(core, U)
    _orthogonalize!(p)
    return p
end

function adaptive_tucker(
    key, manifold, dims::NTuple{D,Int64}, initial_ranks::NTuple{D,Int64}, cg_method, initial_point::AbstractManifoldPoint, max_ranks::NTuple{D,Int64},
    verbose=false; return_state=false, δ_stop=1e-3, δ_init=1., additional_stopping_criterion=nothing
) where {D}
    ranks = initial_ranks
    M = manifold(dims, ranks)
    p = initial_point
    result = nothing

    while true
        verbose && println("Ranks $(ranks)")

        # Stopping criterion
        δ = (ranks == max_ranks) ? δ_stop : δ_init
        stopping_criterion = StopWhenRelativeRootCostChangeLess(Float64(δ)) | StopAfterIteration(100)
        if !isnothing(additional_stopping_criterion)
            stopping_criterion = additional_stopping_criterion | stopping_criterion
        end

        if return_state
            result = cg_method(M, p, stopping_criterion)
            p = result.state.state.p
        else
            p = cg_method(M, p, stopping_criterion)
        end

        if ranks == max_ranks
            verbose && println("Stopping, reached max_ranks.")
            break
        end

        # increase_ranks
        increase_by = min.(max_ranks .- ranks, 1)
        ranks = ranks .+ increase_by
        M = manifold(dims, ranks)
        p = increase_ranks(key, M, p)
    end
    if return_state
        return result
    else
        return p
    end
end