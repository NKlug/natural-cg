using ManifoldsBase
using LinearAlgebra
using Random

# adapted from https://github.com/JuliaManifolds/Manifolds.jl/blob/master/src/manifolds/FixedRankMatrices.jl

struct TuckerParameters{D} <: AbstractManifold{ℝ}
    size::NTuple{D, Int}
    ranks::NTuple{D, Int}
end

function TuckerParameters(
    size::NTuple{D, Int}, ranks::NTuple{D, Int}
) where {D}
    return TuckerParameters{D}(size, ranks)
end

function representation_size(M::TuckerParameters)
    size = M.size
    ranks = M.ranks
    return sum(size .* ranks) + prod(ranks)
end

struct TuckerParameterPoint{T, D} <: AbstractManifoldPoint
    core::Array{T, D}
    U::NTuple{D, Matrix{T}}
end

Base.:(==)(x::TuckerParameterPoint{T, D}, y::TuckerParameterPoint{T, D}) where {T, D} = (x.core == y.core) && all(x.U[i] == y.U[i] for i in 1:D)
Base.eltype(p::TuckerParameterPoint{T, D}) where {T, D}= Base.eltype(p.core)
Base.copy(p::TuckerParameterPoint{T, D}) where {T, D} = TuckerParameterPoint{T, D}(copy(p.core), deepcopy(p.U))


struct TuckerParameterTangentVector{T, D} <: AbstractTangentVector
    core::Array{T, D}
    U::NTuple{D, Matrix{T}}
end


Base.:*(v::TuckerParameterTangentVector{T, D}, s::Number) where {T, D}= TuckerParameterTangentVector{T, D}(v.core * s, v.U .* s)
Base.:*(s::Number, v::TuckerParameterTangentVector{T, D}) where {T, D}= TuckerParameterTangentVector{T, D}(s * v.core, s .* v.U)
Base.:/(v::TuckerParameterTangentVector{T, D}, s::Number) where {T, D}= TuckerParameterTangentVector{T, D}(v.core / s, v.U ./ s)
function Base.:+(v::TuckerParameterTangentVector{T, D}, w::TuckerParameterTangentVector{T, D}) where {T, D}
    return TuckerParameterTangentVector{T, D}(v.core + w.core, v.U + w.U)
end
function Base.:-(v::TuckerParameterTangentVector{T, D}, w::TuckerParameterTangentVector{T, D}) where {T, D}
    return TuckerParameterTangentVector{T, D}(v.core - w.core, v.U .- w.U)
end
Base.:-(v::TuckerParameterTangentVector{T, D}) where {T, D} = TuckerParameterTangentVector{T, D}(-v.core, ntuple(i -> -v.U[i], D))
Base.:+(v::TuckerParameterTangentVector{T, D}) where {T, D} = TuckerParameterTangentVector{T, D}(v.core, v.U)
function Base.:(==)(v::TuckerParameterTangentVector{T, D}, w::TuckerParameterTangentVector{T, D}) where {T, D}
    return (v.core == w.core) && all(v.U[i] == w.U[i] for i in 1:D)
end

function to_vector(M::TuckerParameters, X::TuckerParameterTangentVector)::Vector{Float64}
    v = Vector{Float64}(undef, representation_size(M))
    return to_vector!(M, v, X)
end

function to_vector!(::TuckerParameters, v::Vector{Float64}, X::TuckerParameterTangentVector)::Vector{Float64}
    i = 1
    copyto!(v, i, X.core)
    i += length(X.core)
    for U in X.U
        copyto!(v, i, U)
        i += length(U)
    end
    return v
end


function from_vector!(::TuckerParameters, X::TuckerParameterTangentVector,v::Vector{Float64})
    offset = length(X.core)
    copyto!(vec(X.core), 1, v, 1, offset)
    for U in X.U
        n = length(U)
        copyto!(vec(U), 1, v, offset + 1, n)
        offset += n
    end
    return X
end

ManifoldsBase.allocate(p::TuckerParameterPoint{T, D}) where {T, D} = TuckerParameterPoint{T, D}(allocate(p.core), allocate(p.U))
function ManifoldsBase.allocate(p::TuckerParameterPoint{T, D}, ::Type{T}) where {T, D}
    return TuckerParameterPoint{T, D}(allocate(p.core, T), allocate(p.U, T))
end
function ManifoldsBase.allocate(X::TuckerParameterTangentVector{T, D}) where {T, D}
    return TuckerParameterTangentVector(allocate(X.core), allocate(X.U))
end
function ManifoldsBase.allocate(X::TuckerParameterTangentVector{T, D}, ::Type{T}) where {T, D}
    return TuckerParameterTangentVector{T, D}(allocate(X.core, T), allocate(X.U, T))
end


function ManifoldsBase.allocate_result(::TuckerParameters, f, p::TuckerParameterPoint{T, D}) where {T, D}
    return allocate(p)
end

function ManifoldsBase.allocate_result(::TuckerParameters, f, X::TuckerParameterTangentVector{T, D}) where {T, D}
    return allocate(X)
end

function ManifoldsBase.allocate_result(M::TuckerParameters, ::typeof(rand))
    dims, ranks = M.size, M.ranks
    core = zeros(ranks...)
    factors = map((a, b) -> zeros(a, b), dims, ranks)
    return TuckerParameterPoint(core, factors)
end

Base.copy(v::TuckerParameterTangentVector{T, D}) where {T, D} = TuckerParameterTangentVector{T, D}(copy(v.core), deepcopy(v.U))

# Tuple-like broadcasting of tangent vector
function Broadcast.BroadcastStyle(::Type{TuckerParameterTangentVector{T, D}}) where {T, D}
    return Broadcast.Style{TuckerParameterTangentVector{Any, D}}()
end
function Broadcast.BroadcastStyle(
        ::Broadcast.AbstractArrayStyle{0}, b::Broadcast.Style{<:TuckerParameterTangentVector},
    )
    return b
end

function Broadcast.instantiate(
        bc::Broadcast.Broadcasted{Broadcast.Style{TuckerParameterTangentVector{Any, D}}, Nothing},
    ) where {D}
    return bc
end
function Broadcast.instantiate(
        bc::Broadcast.Broadcasted{Broadcast.Style{TuckerParameterTangentVector{Any, D}}},
    ) where {D}
    Broadcast.check_broadcast_axes(bc.axes, bc.args...)
    return bc
end

Broadcast.broadcastable(v::TuckerParameterTangentVector) = v

@inline function Base.copy(bc::Broadcast.Broadcasted{Broadcast.Style{TuckerParameterTangentVector{T, D}}}) where {T, D}
    return TuckerParameterTangentVector{T, D}(
        @inbounds(Broadcast._broadcast_getindex(bc, Val(:core))),                  # COV_EXCL_LINE
        ntuple(i -> @inbounds(Broadcast._broadcast_getindex(bc, Val((:U, i)))), Val(D))
    )
end

Base.@propagate_inbounds function Broadcast._broadcast_getindex(
        v::TuckerParameterTangentVector, ::Val{I},
    ) where {I}
    if I isa Symbol
        return getfield(v, I)
    else
        return getfield(v, I[1])[I[2]]
    end
end

Base.axes(::TuckerParameterTangentVector{T, D}) where {T, D} = ()

@inline function Base.copyto!(
        dest::TuckerParameterTangentVector,
        bc::Broadcast.Broadcasted{Broadcast.Style{TuckerParameterTangentVector{Any, D}}},
    ) where {D}
    # Performance optimization: broadcast!(identity, dest, A) is equivalent to copyto!(dest, A) if indices match
    if bc.f === identity && bc.args isa Tuple{TuckerParameterTangentVector} # only a single input argument to broadcast!
        A = bc.args[1]
        return copyto!(dest, A)
    end
    bc′ = Broadcast.preprocess(dest, bc)
    copyto!(dest.core, Broadcast._broadcast_getindex(bc′, Val(:core)))
    for i in 1:D
        copyto!(dest.U[i], Broadcast._broadcast_getindex(bc, Val((:U, i))))
    end
    return dest
end


function Base.copyto!(p::TuckerParameterPoint{T, D}, q::TuckerParameterPoint{T, D}) where {T, D}
    copyto!(p.core, q.core)
    for i in 1:D
        copyto!(p.U[i], q.U[i])
    end
    return p
end
function Base.copyto!(X::TuckerParameterTangentVector{T, D}, Y::TuckerParameterTangentVector{T, D}) where {T, D}
    copyto!(X.core, Y.core)
    for i in 1:D
        copyto!(X.U[i], Y.U[i])
    end
    return X
end
@inline function Base.copyto!(
        dest::TuckerParameterTangentVector{T, D},
        bc::Broadcast.Broadcasted,
    ) where {T, D}
    # Performance optimization: broadcast!(identity, dest, A) is equivalent to copyto!(dest, A) if indices match
    if bc.f === identity && bc.args isa Tuple{TuckerParameterTangentVector} # only a single input argument to broadcast!
        A = bc.args[1]
        return copyto!(dest, A)
    end
    bc′ = Broadcast.preprocess(dest, bc)
    copyto!(dest.core, Broadcast._broadcast_getindex(bc′, Val(:core)))
    for i in 1:D
        copyto!(dest.U[i], Broadcast._broadcast_getindex(bc, Val((:U, i))))
    end
    return dest
end

metric(::TuckerParameters) = EuclideanMetric()


default_retraction_method(::TuckerParameterPoint{T, D}) where {T, D} = ProjectionRetraction()

default_vector_transport_method(::TuckerParameterPoint{T, D}) where {T, D} = ProjectionTransport()

function ManifoldsBase.embed(::TuckerParameters{D}, p::TuckerParameterPoint{T, D}) where {T, D}
    return [p.core, p.U...]
end

function ManifoldsBase.embed!(::TuckerParameters{D}, q, p::TuckerParameterPoint{T, D}) where {T, D}
    return copyto!(q, [p.core, p.U...])
end

function ManifoldsBase.get_embedding(M::TuckerParameters{D}) where {D}
    size = M.size
    ranks = M.ranks
    return Euclidean(prod(ranks) + sum(ranks .* size), k; field=ℝ, parameter=:field)
end

function ManifoldsBase.get_embedding_type(::TuckerParameters{D}) where {D}
    return ManifoldsBase.EmbeddedManifoldType(ManifoldsBase.DirectEmbedding())
end

function ManifoldsBase.inner(::TuckerParameters{D}, ::TuckerParameterPoint{T, D}, v::TuckerParameterTangentVector{T, D}, w::TuckerParameterTangentVector{T, D}) where {T, D}
    return dot(v.core, w.core) + sum(dot(v.U[i], w.U[i]) for i in 1:D)
end

function _isapprox(::TuckerParameters{D}, p::TuckerParameterPoint{T, D}, q::TuckerParameterPoint{T, D}; kwargs...) where {T, D}
    return isapprox(p.core, q.core; kwargs...) && all(isapprox(p.U[i], q.U[i]; kwargs...) for i in 1:D)
end
function _isapprox(
    ::TuckerParameters,
    ::TuckerParameterPoint{T, D},
    X::TuckerParameterTangentVector{T, D},
    Y::TuckerParameterTangentVector{T, D};
    kwargs...,
) where {T, D}
    return isapprox(X.core, Y.core; kwargs...) && all(isapprox(X.U[i], Y.U[i]; kwargs...) for i in 1:D)
end

is_flat(M::TuckerParameters) = true

function ManifoldsBase.number_eltype(p::TuckerParameterPoint{T, D}) where {T, D}
    return typeof(one(eltype(p.core)) + one(eltype(p.U[1])))
end
function ManifoldsBase.number_eltype(X::TuckerParameterTangentVector{T, D}) where {T, D}
    return typeof(one(eltype(X.core)) + one(eltype(X.U[1])))
end

function ManifoldsBase.project!(::TuckerParameters{D}, Y::TuckerParameterTangentVector{T, D}, ::TuckerParameterPoint{T, D}, X::TuckerParameterTangentVector{T, D}) where {T, D}
    return copyto!(Y, X)
end

function Random.rand(M::TuckerParameters{D}; vector_at=nothing, kwargs...) where {D}
    return rand(Random.default_rng(), M; vector_at=vector_at, kwargs...)
end
function Random.rand(rng::AbstractRNG, M::TuckerParameters{D}; vector_at=nothing, kwargs...) where {D}
    size = M.size
    ranks = M.ranks
    if vector_at === nothing
        p = TuckerParameterPoint{Float64, D}(
            Array{Float64, D}(undef, ranks),
            ntuple(i -> Matrix{Float64}(undef, size[i], ranks[i]), D)
        )
        return rand!(rng, M, p; kwargs...)
    else
        X = TuckerParameterTangentVector{Float64, D}(
             Array{Float64, D}(undef, ranks),
            ntuple(i -> Matrix{Float64}(undef, size[i], ranks[i]), D)
        )
        return rand!(rng, M, X; vector_at, kwargs...)
    end
end

function Random.rand!(
    rng::AbstractRNG,
    M::TuckerParameters{D},
    pX;
    vector_at=nothing,
    kwargs...,
) where {D}
    size = M.size
    ranks = M.ranks
    if vector_at === nothing
        core = rand(rng, ranks...; kwargs...)
        U = ntuple(i -> rand(rng, size[i], ranks[i]; kwargs...), D)
        copyto!(pX, TuckerParameterPoint{Float64, D}(core, U))
    else
        core = rand(rng, ranks...)
        U = ntuple(i -> rand(rng, size[i], ranks[i]), D)
        copyto!(pX, TuckerParameterTangentVector{Float64, D}(core, U))
    end
    return pX
end

function Manifolds.exp!(::TuckerParameters{D}, q, p, X) where D 
    copyto!(q, p)
    q.core .+= X.core
    for i in eachindex(X.U)
        q.U[i] .+= X.U[i]
    end
    return q
end

function ManifoldsBase.retract_project!(
    M::TuckerParameters{D},
    q::TuckerParameterPoint{T, D},
    p::TuckerParameterPoint{T, D},
    X::TuckerParameterTangentVector{T, D},
) where {T, D}
    return retract_project_fused!(M, q, p, X, one(eltype(p)))
end

# flat space retraction with subsequent orthogonalization
function ManifoldsBase.retract_project_fused!(
    ::TuckerParameters{D},
    q::TuckerParameterPoint{T, D},
    p::TuckerParameterPoint{T, D},
    X::TuckerParameterTangentVector{T, D},
    t::Number,
) where {T, D}
    tX = t * X
    copyto!(q.core, p.core + tX.core)
    for i in 1:D
        copyto!(q.U[i], p.U[i] + tX.U[i])
    end
    _orthogonalize!(q)
    return q
end

function Base.show(
    io::IO,
    ::TuckerParameters,
)
    return print(io, "TuckerParameters()")
end
function Base.show(io::IO, M::TuckerParameters)
    size = M.size
    ranks = M.ranks
    return print(io, "TuckerParameters($(size), $(ranks))")
end
function Base.show(io::IO, ::MIME"text/plain", p::TuckerParameterPoint{T, D}) where {T, D}
    pre = " "
    summary(io, p)
    println(io, "\ncore:")
    su = sprint(Manopt.show, "text/plain", p.core; context=io, sizehint=0)
    su = replace(su, '\n' => "\n$(pre)")
    println(io, pre, su)
    println(io, "U:")
    sv = " "
    for i in 1:D
        sv *= sprint(Manopt.show, "text/plain", p.U[i]; context=io, sizehint=0)
        sv *= "\n"
        sv = replace(sv, '\n' => "\n$(pre)")
    end
    return print(io, pre, sv)
end
function Base.show(io::IO, ::MIME"text/plain", X::TuckerParameterTangentVector{T, D}) where {T, D}
    pre = " "
    summary(io, X)
    for d in eachindex(X.U)
        println(io, string("\nU̇ factor ", d, ":"))
        su = sprint(Manopt.show, "text/plain", X.U[d]; context = io, sizehint = 0)
        su = replace(su, '\n' => "\n$(pre)")
        println(io, pre, su)
    end
    println(io, "\nĊ factor:")
    su = sprint(Manopt.show, "text/plain", X.core; context = io, sizehint = 0)
    su = replace(su, '\n' => "\n$(pre)")
    return print(io, pre, su)
end

function vector_transport_to_project!(::TuckerParameters{D}, Y::TuckerParameterTangentVector{T, D}, ::TuckerParameterPoint{T, D}, X::TuckerParameterTangentVector{T, D}, ::TuckerParameterPoint{T, D}) where {T, D}
    return copyto!(Y, X)
end

function ManifoldsBase.zero_vector(M::TuckerParameters{D}, p::TuckerParameterPoint{T, D}) where {T, D}
    size = M.size
    ranks = M.ranks
    v = TuckerParameterTangentVector{T, D}(
        zeros(eltype(p.core), ranks...),
        ntuple(i -> zeros(eltype(p.U[i]), size[i], ranks[i]), D)
    )
    return v
end

function ManifoldsBase.zero_vector!(::TuckerParameters, X::TuckerParameterTangentVector{T, D}, p::TuckerParameterPoint{T, D}) where {T, D}
    X.core .= zero(eltype(p.core))
    for i in 1:D
        X.U[i] .= zero(eltype(p.U[i]))
    end
    return X
end
