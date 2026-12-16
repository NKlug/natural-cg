using ManifoldsBase
using LinearAlgebra

struct NaturalProjectionTransport <: ManifoldsBase.AbstractLinearVectorTransportMethod
    parametrization_operator!
    λ
end
function NaturalProjectionTransport(parametrization_operator!)
    return NaturalProjectionTransport(parametrization_operator!, 0.)
end

function ManifoldsBase._vector_transport_to!(
    M::AbstractManifold,
    Y,
    p,
    X,
    q,
    npt::NaturalProjectionTransport,
    kwargs...,
)
    return vector_transport_to_natural_project!(M, Y, p, X, q, npt; kwargs...)
end

function vector_transport_to_natural_project!(
    M::AbstractManifold, Y, p_old, X, p, npt::NaturalProjectionTransport)
    rhs = allocate(X)
    rhs = npt.parametrization_operator!(M, rhs, p, p_old, X)

    s = representation_size(M)
    λ_reg = npt.λ

    # create wrapper that works with vectors only. Could be made more performant in future
    Y1 = ManifoldsBase.allocate(X)
    Z = ManifoldsBase.allocate(X)
    v = copy(to_vector(M, X))
    function f(x)
        from_vector!(M, Z, x)
        Y1 = npt.parametrization_operator!(M, Y1, p, p, Z)
        to_vector!(M, v, Y1)
        # Add regularization
        v .+= λ_reg .* x
        return v
    end
    L = LinearMap(f, s, s)
 
    sol = cg!(zeros(size(v)), L, to_vector(M, rhs);
        abstol=0.0, reltol=eps(Float64)
    )  

    Y = from_vector!(M, Y, sol)
    return Y
end
