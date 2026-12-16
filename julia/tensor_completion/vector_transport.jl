# project X at p onto T_q and store in Y
function Manifolds.vector_transport_to_project!(M::Tucker, Y::TuckerTangentVector{T,D}, p::TuckerPoint{T,D}, X::TuckerTangentVector{T,D}, q::TuckerPoint{T,D}) where {T,D}
    dims, ranks = Manifolds.get_parameter(M.size)

    # allocate variables for intermediate results
    factors = Vector{Matrix{T}}(undef, D)
    new_core = Array{T,D}(undef, ranks)
    T1 = Array{T, D}(undef, ranks)
    T2 = Array{T, D}(undef, ranks)
    Ci = [Matrix{T}(undef, (ranks[i], ranks[i])) for i in 1:D]
    Ui = [Matrix{T}(undef, dims[i], ranks[i]) for i in 1:D]
    Vi = [Matrix{T}(undef, dims[i], ranks[i]) for i in 1:D]

    # compute p.hosvd.U[i] * q.hosvd.U[i] and store as intermediate result
    pUi_qUi = [Matrix{T}(undef, r, r) for r in ranks]
    for i in 1:D
        pUi_qUi[i] .= p.hosvd.U[i]' * q.hosvd.U[i]
    end

    # compute X.U̇[i] * q.hosvd.U[i] and store as intermediate result
    XUi_qUi = [Matrix{T}(undef, r, r) for r in ranks]
    for i in 1:D
        XUi_qUi[i] .= X.U̇[i]' * q.hosvd.U[i]
    end

    # compute Y.U[i]
    for i in 1:D
        E = Ci[i]
        U = Ui[i]
        V = Vi[i]
        vars = (V, U, E, T1, T2)

        Σ_inv = (1 ./ (q.hosvd.σ[i] .^ 2))

        # first compute summand for k = i, so we can then directly write into Y.U[i] (this is only a problem if X === Y)
        _compute_projection_summand!(Y.U̇[i], vars, p.hosvd.core, X.U̇[i], q, Σ_inv, pUi_qUi, i, false)

        # compute summand for core
        _compute_projection_summand!(Y.U̇[i], vars, X.Ċ, p.hosvd.U[i], q, Σ_inv, pUi_qUi, i, true)

        # compute remaining summands
        for k in 1:D
            if k ≠ i
                factors .= pUi_qUi
                factors[k] = XUi_qUi[k]
                _compute_projection_summand!(Y.U̇[i], vars, p.hosvd.core, p.hosvd.U[i], q, Σ_inv, factors, i, true)
            end
        end
    end

    # compute Y.Ċ
    _contract_with_factors!(new_core, T1, T2, X.Ċ, pUi_qUi, false)
    for k in 1:D
        factors = copy(pUi_qUi)
        factors[k] = XUi_qUi[k]
        _contract_with_factors!(new_core, T1, T2, p.hosvd.core, factors, true)
    end
    Y.Ċ .= new_core

    return Y
end

function _compute_projection_summand!(
    result::Matrix{T}, 
    vars::NTuple{5, Array{T}}, 
    core::Array{T, D}, 
    Ui::Matrix{T}, 
    q::TuckerPoint{T, D}, 
    Σ_inv::Vector{T},
    factors::Vector{Matrix{T}}, 
    i::Int64, 
    add_to_result::Bool
    ) where {T, D}

    V, U, E, T1, T2 = vars
    _contract_with_partial_factors!(T1, T2, core, factors, i)
    _contract_core_with_ginv!(E, T1, q.hosvd.core, Σ_inv, Val(i))
    mul!(U, Ui, E)
    V .= U
    @tullio V[n, r] += (-1) * U[j, r] * q.hosvd.U[$i][j, k] * q.hosvd.U[$i][n, k]
    if add_to_result
        result .+= V
    else
        result .= V
    end
    return result
end


# for D = 3, k = 1: computes result[n1, r2, r3] = core[k1, k2, k3] * factors[2][k2, r2] * factors[3][k3, r3]
function _contract_with_partial_factors!(result::Array{T, D}, T1::Array{T, D}, core::Array{T, D}, factors::Vector{Matrix{T}}, k::Int64) where {T, D}
    T2 = result

    T1 .= core
    for i in 1:D
        if i ≠ k
            _contract_with_factor!(T2, T1, factors[i], Val(i))
            T1, T2 = T2, T1
        end
    end
    result .= T1
    return result
end

# for D = 3: computes result[r1, r2, r3] = core[k1, k2, k3] * factors[1][k1, r1] * factors[2][k2, r2] * factors[3][k3, r3]
function _contract_with_factors!(result::Array{T, D}, T1::Array{T, D}, T2::Array{T, D}, core::Array{T, D}, factors::Vector{Matrix{T}}, add_to_result::Bool) where {T, D}
    _contract_with_factor!(T1, core, factors[1], Val(1))
    for i in 2:D
        _contract_with_factor!(T2, T1, factors[i], Val(i))
        T1, T2 = T2, T1
    end
    if add_to_result
        result .+= T1
    else
        result .= T1
    end
    return result
end

for d in 2:D_MAX
    for N in 1:d
        K1 = [Symbol(:k, n) for n in 1:d]
        K1[N] = :n
        K2 = [Symbol(:k, n) for n in 1:d]
        K2[N] = :j
        rhs = :(core1[$(K1...)] * core2[$(K2...)] * Σ_inv[j])
        lhs = :(result[n, j])
        ex = quote 
            # for d = 3, N = 1: computes result[n1, r1] = core1[n1, i2, i3] * core2[r1, i2, i3] * Σ_inv[r1]
            function _contract_core_with_ginv!(result::Matrix{T}, core1::Array{T, $(d)}, core2::Array{T, $(d)}, Σ_inv::Vector{T}, ::Val{$N}) where {T}
                return @tullio $lhs = $rhs
            end
        end
        eval(ex)

        K = [Symbol(:k, n) for n in 1:d]
        K[N] = :k
        R = copy(K)
        R[N] = :r
        rhs = :(core[$(K...)] * F[k, r])
        lhs = :(result[$(R...)])
        ex = quote
            # for d = 3, N = 1: computes result[k, r2, r3] = core[r, r2, r3] * F[k, r]
            function _contract_with_factor!(result::Array{T, $(d)}, core::Array{T, $(d)}, F::AbstractMatrix{T}, ::Val{$N}) where {T}
                return @tullio $lhs = $rhs
            end
        end
        eval(ex)
    end
end
