using LinearAlgebra
using Manopt
import Manopt: AbstractInitialLinesearchGuess
using Manifolds
using ManifoldsBase
using Tullio
using Printf
include("../custom_cg/custom_cg.jl")

include("TuckerParameterManifold.jl")
include("masked_contraction.jl")
include("vector_transport.jl")
include("hosvd_retraction.jl")
include("stopping_criterion.jl")

struct TensorCompletionStorage{D}
    p::Union{TuckerParameterPoint,TuckerPoint}
    dist::Vector{Float64}
    mask::NTuple{D,Vector{Int64}}
    target::Vector{Float64}
end
function TensorCompletionStorage(M::AbstractManifold, target::Vector{Float64}, mask::NTuple{D,Vector{Int64}}) where {D}
    dist = Vector{Float64}(undef, length(target))
    p = rand(M)
    return TensorCompletionStorage{D}(p, dist, mask, target)
end

function get_distance_to_target(tcs::TensorCompletionStorage, p::Union{TuckerParameterPoint,TuckerPoint})
    if p != tcs.p
        copyto!(tcs.p, p)
        masked_contract!(tcs.dist, p, tcs.mask)
        tcs.dist .-= tcs.target
    end
    return tcs.dist
end

struct TensorCompletionError
    tcs::TensorCompletionStorage
    _v::Vector{Float64}
end
function TensorCompletionError(tcs::TensorCompletionStorage{D}) where {D}
    _v = Vector{Float64}(undef, length(tcs.dist))
    return TensorCompletionError(tcs, _v)
end

function (mce::TensorCompletionError)(::Union{Tucker,TuckerParameters}, p::Union{TuckerPoint,TuckerParameterPoint})
    mce._v .= get_distance_to_target(mce.tcs, p)
    mce._v .^= 2
    return 0.5 * sum(mce._v)
end

struct TensorCompletionGradient{D}
    tcs::TensorCompletionStorage
    dims::NTuple{D,Int64}
    ranks::NTuple{D,Int64}
    mask::NTuple{D,Vector{Int64}}
    _v::Vector{Float64}
    _partial_core::Vector{Array{Float64,D}}
    _U::Vector{Matrix{Float64}}
end
function TensorCompletionGradient(dims, ranks, mask::NTuple{D,Vector{Int64}}, tcs::TensorCompletionStorage{D}) where D
    _v = Vector{Float64}(undef, length(tcs.target))
    _partial_core = Vector{Array{Float64,D}}(undef, D)
    _U = [Matrix{Float64}(undef, dims[i], ranks[i]) for i in 1:D]
    for i in 1:D
        d = (ranks[1:(i-1)]..., dims[i], ranks[(i+1):end]...)
        partial_core = Array{Float64,3}(undef, d)
        _partial_core[i] = partial_core
    end
    return TensorCompletionGradient(tcs, dims, ranks, mask, _v, _partial_core, _U)
end

function (tcg::TensorCompletionGradient)(::Tucker, X::TuckerTangentVector{T,D}, p::TuckerPoint{T,D}) where {T,D}
    tcg._v .= get_distance_to_target(tcg.tcs, p)

    # compute projected factors
    for i in 1:D
        partial_core = _contract_partial_sparse_core_U!(tcg._partial_core[i], tcg.dims, tcg.ranks, tcg._v, p.hosvd.U, tcg.mask, Val(i))
        Σ_inv = (1 ./ (p.hosvd.σ[i] .^ 2))
        _contract_core_with_ginv!(X.U̇[i], partial_core, p.hosvd.core, Σ_inv, Val(i))

        # we cannot have the same tensor on the left and on the right in Tullio, so we have to write into a copy
        tcg._U[i] .= X.U̇[i]
        X_Ui = X.U̇[i]
        @tullio X_Ui[n, r] += (-1) * tcg._U[$i][k, r] * p.hosvd.U[$i][k, j] * p.hosvd.U[$i][n, j]
    end

    # compute projected core from first partial core
    @tullio X.Ċ[r1, r2, r3] = tcg._partial_core[1][j, r2, r3] * p.hosvd.U[1][j, r1]

    return X
end

function (tcg::TensorCompletionGradient)(::TuckerParameters, X::TuckerParameterTangentVector{T,D}, p::TuckerParameterPoint{T,D}) where {T,D}
    tcg._v .= get_distance_to_target(tcg.tcs, p)

    # apply adjoint of embedding (core, U1, U2, U3) ↦ core x U1 x U2 x U3
    # for factors
    for i in 1:D
        partial_core = _contract_partial_sparse_core_U!(tcg._partial_core[i], tcg.dims, tcg.ranks, tcg._v, p.U, tcg.mask, Val(i))
        _contract_with_core!(X.U[i], partial_core, p.core, Val(i))
    end

    # for core
    @tullio X.core[r1, r2, r3] = tcg._partial_core[1][j, r2, r3] * p.U[1][j, r1]
    return X
end

struct TuckerParametrizationTransform{T,D}
    T1::Array{T,D}
    C1::Array{T,D}
    Cs::Vector{Matrix{T}}
    factors::Vector{Matrix{T}}
    XUi_p1Ui::Vector{Matrix{T}}
    p2Ui_p1Ui::Vector{Matrix{T}}
end
function TuckerParametrizationTransform{T,D}(M::TuckerParameters{D}) where {T,D}
    ranks = M.ranks
    T1 = Array{T,D}(undef, ranks)
    C1 = Array{T,D}(undef, ranks)
    Cs = [Matrix{T}(undef, r, r) for r in ranks]
    factors = Vector{Matrix{T}}(undef, D)
    XUi_p1Ui = [Matrix{T}(undef, r, r) for r in ranks]
    p2Ui_p1Ui = [Matrix{T}(undef, r, r) for r in ranks]
    return TuckerParametrizationTransform(T1, C1, Cs, factors, XUi_p1Ui, p2Ui_p1Ui)
end

# compute Y = Dg(p1)*Dg(p2)[X]
function (tpt::TuckerParametrizationTransform)(
    ::TuckerParameters, Y::TuckerParameterTangentVector{T,D}, p1::TuckerParameterPoint{T,D}, p2::TuckerParameterPoint{T,D}, X::TuckerParameterTangentVector{T,D}
) where {T,D}
    # for safety assert that Y !== X
    @assert Y !== X

    T1 = tpt.T1
    C1 = tpt.C1
    Cs = tpt.Cs
    factors = tpt.factors
    XUi_p1Ui = tpt.XUi_p1Ui
    p2Ui_p1Ui = tpt.p2Ui_p1Ui

    # compute X.U[i] * p1.U[i] and store as intermediate result
    for i in 1:D
        XUi_p1Ui[i] .= X.U[i]' * p1.U[i]
    end
    # compute p2.U[i] * p1.U[i] and store as intermediate result
    for i in 1:D
        p2Ui_p1Ui[i] .= p2.U[i]' * p1.U[i]
    end

    # compute factors of Y
    for i in 1:D
        C2 = Cs[i]

        # compute for core of X
        _contract_with_partial_factors!(C1, T1, X.core, p2Ui_p1Ui, i)
        _contract_with_core!(C2, C1, p1.core, Val(i))
        mul!(Y.U[i], p2.U[i], C2)

        # compute for factors of X
        for k in 1:D
            factors .= p2Ui_p1Ui
            factors[k] = XUi_p1Ui[k]

            _contract_with_partial_factors!(C1, T1, p2.core, factors, i)
            _contract_with_core!(C2, C1, p1.core, Val(i))

            if i == k
                mul!(Y.U[i], X.U[i], C2, true, true)
            else
                mul!(Y.U[i], p2.U[i], C2, true, true)
            end
        end
    end

    # compute core of Y
    _contract_with_factors!(Y.core, T1, C1, X.core, p2Ui_p1Ui, false)
    # compute for factors of X
    for k in 1:D
        factors .= p2Ui_p1Ui
        factors[k] = XUi_p1Ui[k]
        _contract_with_factors!(Y.core, T1, C1, p2.core, factors, true)
    end

    return Y
end

function (tpt::TuckerParametrizationTransform)(::Val{:BlockDiagonal},
    ::TuckerParameters, Y::TuckerParameterTangentVector{T,D}, p1::TuckerParameterPoint{T,D}, p2::TuckerParameterPoint{T,D}, X::TuckerParameterTangentVector{T,D}
) where {T,D}
    # for safety assert that Y !== X
    @assert Y !== X

    T1 = tpt.T1
    C1 = tpt.C1
    Cs = tpt.Cs
    p2Ui_p1Ui = tpt.p2Ui_p1Ui

    # compute p2.U[i] * p1.U[i] and store as intermediate result. If p1 == p2 and the factors of p2 are orthogonal, this will be the identity.
    for i in 1:D
        p2Ui_p1Ui[i] .= p2.U[i]' * p1.U[i]
    end

    # compute factors of Y
    for i in 1:D
        C2 = Cs[i]

        _contract_with_partial_factors!(C1, T1, p2.core, p2Ui_p1Ui, i)
        _contract_with_core!(C2, C1, p1.core, Val(i))
        mul!(Y.U[i], X.U[i], C2)
    end

    # compute core of Y. If p1 == p2 and the factors of p2 are orthogonal, this just copies X.core to Y.core
    _contract_with_factors!(Y.core, T1, C1, X.core, p2Ui_p1Ui, false)
    
    # regularization
    λ = 1e-3
    Y .+= λ * X
    return Y
end
function (tpt::TuckerParametrizationTransform)(::Val{:DiagonalPreConditioner}, M::TuckerParameters, p::TuckerParameterPoint{T,D}) where {T,D}
    C1 = tpt.C1
    Cs = tpt.Cs
    dims, ranks = M.size, M.ranks

    d = zeros(Float64, representation_size(M))

    i = 1
    d[1:prod(ranks)] .= 1.0
    i += prod(ranks)
    # compute factors of Y
    for j in 1:D
        C2 = Cs[j]
        _contract_with_core!(C2, p.core, p.core, Val(j))
        copyto!(d, i, diag(C2))
        i += dims[j] * ranks[j]
    end
    # regularization
    λ = 1e-1
    d .+= λ
    return d
end

struct TensorCompletionArmijoInitialGuess{D} <: AbstractInitialLinesearchGuess
    tcs::TensorCompletionStorage
    mask::NTuple{D,Vector{Int64}}
    _v::Vector{Float64}
    _η::Vector{Float64}
end
function TensorCompletionArmijoInitialGuess(mask::NTuple{D,Vector{Int64}}, tcs::TensorCompletionStorage) where {D}
    _v = Vector{Float64}(undef, length(tcs.target))
    _η = Vector{Float64}(undef, length(tcs.target))
    return TensorCompletionArmijoInitialGuess{D}(tcs, mask, _v, _η)
end


function (tcg::TensorCompletionArmijoInitialGuess)(::AbstractManoptProblem{T1}, cgs, k, last_stepsize, η::TuckerParameterTangentVector{T,D}) where {T1<:TuckerParameters,T,D}
    p = cgs.p
    tcg._v .= get_distance_to_target(tcg.tcs, p)

    # core: η.core x p.U[1] x p.U[2] x p.U[3]
    masked_contract!(tcg._η, η.core, p.U, tcg.mask)
    # factors: p.core x p.U[1] x η.U[2] x p.U[3], ...
    for i in 1:D
        factors = collect(p.U)
        factors[i] = η.U[i]
        factors = ntuple(i -> factors[i], D)
        add_masked_contract!(tcg._η, p.core, factors, tcg.mask)
    end
    x = -dot(tcg._η, tcg._v) / dot(tcg._η, tcg._η)
    # println("Initial stepsize: ", x)
    return x
end

function (tcg::TensorCompletionArmijoInitialGuess)(::AbstractManoptProblem{T1}, cgs, k, last_stepsize, η::TuckerTangentVector{T,D}) where {T1<:Tucker,T,D}
    p = cgs.p
    tcg._v .= get_distance_to_target(tcg.tcs, p)

    # core: η.Ċ x p.U[1] x p.U[2] x p.U[3]
    masked_contract!(tcg._η, η.Ċ, p.hosvd.U, tcg.mask)
    # factors: p.Ċ x p.U[1] x η.U[2] x p.U[3], ...
    for i in 1:D
        factors = collect(p.hosvd.U)
        factors[i] = η.U̇[i]
        factors = ntuple(i -> factors[i], D)
        add_masked_contract!(tcg._η, p.hosvd.core, factors, tcg.mask)
    end
    return -dot(tcg._η, tcg._v) / dot(tcg._η, tcg._η)
end

function _orthogonalize!(p::TuckerParameterPoint{T,D}) where {T,D}
    for i in 1:D
        QR = qr(p.U[i])
        p.U[i] .= Matrix(QR.Q)
        tmp_core = copy(p.core)
        _contract_with_factor!(p.core, tmp_core, QR.R', Val(i))
    end
    return p
end

function random_uniform_tensor(key, n, r)
    D = length(r)
    core = rand(key, r...)
    U = ntuple(i -> Matrix{Float64}(undef, n[i], r[i]), D)
    for i in 1:D
        U[i] .= rand(key, n[i], r[i])
    end
    return TuckerPoint(core, U...)
end

function random_from_full_uniform_tensor(key, n, r)
    t = rand(key, n...)
    return TuckerPoint(t, r)
end

function random_tensor_close_to(key, t, ϵ, ranks)
    t = t .+ ϵ * rand(key, size(t))
    return TuckerPoint(t, ranks)
end

function random_gaussian_tensor(key, n, r; σ=1)
    D = length(r)
    core = randn(key, r...) .* σ
    U = ntuple(i -> Matrix{Float64}(undef, n[i], r[i]), D)
    for i in 1:D
        U[i] .= randn(key, n[i], r[i]) .* σ
    end
    return TuckerPoint(core, U...)
end

function random_tensor_with_singular_values(key, dims, ranks, σ_min)
    @assert ranks[1] == ranks[2] == ranks[3]
    r = ranks[1]
    D = length(ranks)
    core = zeros(Float64, ranks)
    σ = exp.(range(0, log(σ_min), r))
    println(σ)
    for i in 1:r
        core[i, i, i] = σ[i]
    end

    U = ntuple(i -> Matrix{Float64}(undef, dims[i], ranks[i]), D)
    for i in 1:D
        U[i] .= Matrix(qr(rand(key, dims[i], ranks[i])).Q)
    end
    return TuckerPoint(core, U...)
end

function random_tensor_with_one_mode_singular_values(key, dims, ranks, σ_min)
    r = ranks[1]
    D = length(ranks)
    core = rand(key, Float64, ranks[1] * ranks[2], ranks[3])
    core = Matrix(qr(core).Q)
    σ = exp.(range(0, log(σ_min), r))
    println(σ)
    core = core * Diagonal(σ)
    core = reshape(core, ranks[1], ranks[2], ranks[3])

    U = ntuple(i -> Matrix{Float64}(undef, dims[i], ranks[i]), D)
    for i in 1:D
        U[i] .= Matrix(qr(rand(key, dims[i], ranks[i])).Q)
    end
    return TuckerPoint(core, U...)
end

function random_cp_tensor_with_singular_values(key, dims, ranks, σ_min)
    @assert ranks[1] == ranks[2] == ranks[3]
    @assert dims[1] == dims[2] == dims[3]

    r = ranks[1]
    d = dims[1]
    D = length(ranks)
    σ = exp.(range(0, log(σ_min), r))

    core = zeros(Float64, ranks)
    for i in 1:r
        core[i, i, i] = 1.
    end

    A = Matrix(qr(rand(key, d, r)).Q) * Diagonal(σ)
    U = ntuple(i -> deepcopy(A), D)

    return TuckerPoint(core, U...)

end