using ManifoldsBase
using Manopt


abstract type AbstractGradientTransformMethod end

struct IdentityGradientTransform <: AbstractGradientTransformMethod end

function transform_gradient!(::AbstractManifold, tX, p, X, ::IdentityGradientTransform)
    return copyto!(tX, X)
end


struct NaturalGradientTransform <: AbstractGradientTransformMethod
    parametrization_operator!
    λ
end
function NaturalGradientTransform(parametrization_operator!)
    return NaturalGradientTransform(parametrization_operator!, 0.)
end

function transform_gradient!(M::AbstractManifold, tX, p, X, ngt::NaturalGradientTransform)
    # wrapper that works with vectors only. Could be made more performant in future by avoiding allocation
    s = representation_size(M)
    Y = ManifoldsBase.allocate(X)
    Z = ManifoldsBase.allocate(X)
    v = copy(to_vector(M, X))

    λ_reg = ngt.λ
    function f(x)
        from_vector!(M, Z, x)
        Y = ngt.parametrization_operator!(M, Y, p, p, Z)
        to_vector!(M, v, Y)
        # Add regularization
        v .+= λ_reg .* x
        return v
    end
    L = LinearMap(f, s, s)
    sol = cg!(zeros(size(v)), L, to_vector(M, X);
        abstol=0.0, reltol=eps(Float64)
    )

    return from_vector!(M, tX, sol)
end
