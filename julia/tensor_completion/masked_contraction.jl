using Manifolds
using LoopVectorization

# for now: hard coded maximum number of dimensions
D_MAX = 3

function masked_contract!(
    result::Vector{Float64}, p::TuckerPoint{T,3}, mask::NTuple{3,Vector{Int64}})::Vector{Float64} where {T}
    return masked_contract!(result, p.hosvd.core, p.hosvd.U, mask)
end

function masked_contract!(
    result::Vector{Float64}, p::TuckerParameterPoint{T,3}, mask::NTuple{3,Vector{Int64}})::Vector{Float64} where {T}
    return masked_contract!(result, p.core, p.U, mask)
end

function masked_contract!(
    result::Vector{Float64}, core::Array{Float64,3}, factors::NTuple{3,Matrix{Float64}}, mask::NTuple{3,Vector{Int64}})::Vector{Float64}
    indices1, indices2, indices3 = mask
    r1, r2, r3 = size(core)
    F1, F2, F3 = factors

    @turbo for q in eachindex(result)
        i1 = indices1[q]
        i2 = indices2[q]
        i3 = indices3[q]

        s = 0.0
        for k1 in 1:r1, k2 in 1:r2, k3 in 1:r3
            s += (
                core[k1, k2, k3]
                * F1[i1, k1]
                * F2[i2, k2]
                * F3[i3, k3]
            )
        end
        result[q] = s
    end
    return result
end

function add_masked_contract!(
    result::Vector{Float64}, core::Array{Float64,3}, factors::NTuple{3,Matrix{Float64}}, mask::NTuple{3,Vector{Int64}})::Vector{Float64}
    indices1, indices2, indices3 = mask
    r1, r2, r3 = size(core)
    F1, F2, F3 = factors

    @turbo for q in eachindex(result)
        i1 = indices1[q]
        i2 = indices2[q]
        i3 = indices3[q]

        s = 0.0
        for k1 in 1:r1, k2 in 1:r2, k3 in 1:r3
            s += (
                core[k1, k2, k3]
                * F1[i1, k1]
                * F2[i2, k2]
                * F3[i3, k3]
            )
        end
        result[q] += s
    end
    return result
end

# #=
#   Create custom functions that compute partial U factors of the gradient.
#   For now, this seems to be the best way without hard-coding essentially the same function D times.
# =#
for N in 1:D_MAX
    M1, M2 = (i for i in 1:D_MAX if i ≠ N)
    n1, n2 = (Symbol(:n, i) for i in 1:D_MAX if i ≠ N)
    L = [Symbol(:r, i) for i in 1:D_MAX]
    L[N] = Symbol(:n, N)
    r1, r2 = (Symbol(:r, i) for i in 1:D_MAX if i ≠ N)

    ex = quote 
        # for N = 1: computes result[n, r2, r3] = v[n, n2, r3] * U[n2, r2] * U[n3, r3] for sparse v
        function _contract_partial_sparse_core_U!(result, dims, ranks, v, U, mask, ::Val{$N})
            indices1, indices2, indices3 = mask
            result .= 0
            @turbo for q in eachindex(v)
                for $r1 in 1:ranks[$M1], $r2 in 1:ranks[$M2]
                    n1 = indices1[q]
                    n2 = indices2[q]
                    n3 = indices3[q]
                    result[$(L...)] += v[q] * U[$M1][$n1, $r1] * U[$M2][$n2, $r2]
                end
            end
            return result
        end
    end
    eval(ex)

    K1 = [Symbol(:k, n) for n in 1:D_MAX]
    K1[N] = :n
    K2 = [Symbol(:k, n) for n in 1:D_MAX]
    K2[N] = :j
    rhs = :(partial_core[$(K1...)] * core[$(K2...)])
    lhs = :(result[n, j])
    ex = quote 
        # for N = 1: computes result[n, j] = partial_core[n, i2, i3] * core[j, i2, i3]
        function _contract_with_core!(result, partial_core, core, ::Val{$N})
            return @tullio $lhs = $rhs
        end
    end
    eval(ex)
end
