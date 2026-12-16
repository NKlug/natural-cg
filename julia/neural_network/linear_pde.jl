sys = pyimport("sys")
sys.path.insert(0, "$(pwd())/julia/neural_network/")
pyt = pyimport("py_linear_pde")
jnp = pyimport("jax.numpy")
np = pyimport("numpy")

function get_parameters(M::ProductManifold, p)
    return ManifoldsBase.submanifold_components(M, p)
end

function Base.copyto!(X::ArrayPartition, Y::Tuple)
    for i in eachindex(Y)
        if !isnothing(Y[i])
            copyto!(X.x[i], Y[i])
        end
    end
end

struct LinearPDEProblem
    inputs
    targets
    μ
    function LinearPDEProblem(inputs, targets; μ=0.2)
        return new(inputs, targets, μ)
    end
end

function (e::LinearPDEProblem)(::Val{:Loss}, M, p)
    params = get_parameters(M, p)
    return loss(e.inputs, e.targets, params)
end

function loss(inputs, targets, params)
    inp = np.asarray(inputs)
    tar = np.asarray(targets)
    par = Tuple(np.asarray(x) for x in params)
    l = pyt.loss(inp, tar, par)
    return pyconvert(Array, l)[1]
end

function nn_forward(inputs, params)
    inp = np.asarray(inputs)
    par = Tuple(np.asarray(x) for x in params)
    x = pyt.nn_forward(inp, par)
    return pyconvert(Array, x)
end

function (e::LinearPDEProblem)(::Val{:Gradient}, M::ProductManifold, X, p)
    par = Tuple(np.asarray(x) for x in get_parameters(M, p))
    inp = np.asarray(e.inputs)
    tar = np.asarray(e.targets)
    g = pyt.grad(inp, tar, par)
    g = Tuple(pyconvert(Array, x) for x in g)
    X .= typeof(X)(g)
    return X
end


struct LinearPDEResidualParametrizationTransform
    cp::LinearPDEProblem
end

function (cpt::LinearPDEResidualParametrizationTransform)(M::ProductManifold, Y, p1, p2, X)
    par1 = Tuple(np.asarray(x) for x in get_parameters(M, p1))
    par2 = Tuple(np.asarray(x) for x in get_parameters(M, p2))
    parX = Tuple(np.asarray(x) for x in get_parameters(M, X))
    inp = np.asarray(cpt.cp.inputs)

    y = pyt.param_transform_residual(inp, par1, par2, parX)

    y = Tuple(pyconvert(Array, x) for x in y)
    Y .= typeof(Y)(y)
    return Y
end

struct LinearPDEFunctionalParametrizationTransform
    cp::LinearPDEProblem
end

function (cpt::LinearPDEFunctionalParametrizationTransform)(M::ProductManifold, Y, p1, p2, X)
    par1 = Tuple(np.asarray(x) for x in get_parameters(M, p1))
    par2 = Tuple(np.asarray(x) for x in get_parameters(M, p2))
    parX = Tuple(np.asarray(x) for x in get_parameters(M, X))
    inp = np.asarray(cpt.cp.inputs)

    y = pyt.param_transform_functional(inp, par1, par2, parX)

    y = Tuple(pyconvert(Array, x) for x in y)
    Y .= typeof(Y)(y)
    return Y
end


struct MSENaturalGradientTransformSVD <: AbstractGradientTransformMethod
    inputs
    λ
end

function transform_gradient!(M::AbstractManifold, tX, p, X, ngt::MSENaturalGradientTransformSVD)
    params = Tuple(np.asarray(x) for x in get_parameters(M, p))
    inputs = np.asarray(ngt.inputs)

    tx = pyt.natural_gradient_residual_SVD_solve(inputs, params, ngt.λ)
    tx = Tuple(pyconvert(Array, x) for x in tx)
    tX .= typeof(tX)(tx)
    
    return tX
end


struct MSENaturalGradientTransportSVD <: ManifoldsBase.AbstractLinearVectorTransportMethod
    inputs
    λ
end


function ManifoldsBase._vector_transport_to!(
    M::AbstractManifold,
    Y,
    p,
    X,
    q,
    npt::MSENaturalGradientTransportSVD,
    kwargs...,
)
    return vector_transport_to_natural_project_svd!(M, Y, p, X, q, npt; kwargs...)
end

function vector_transport_to_natural_project_svd!(M::AbstractManifold, Y, p_old, X, p, npt::MSENaturalGradientTransportSVD)
    params_old = Tuple(np.asarray(x) for x in get_parameters(M, p_old))
    params = Tuple(np.asarray(x) for x in get_parameters(M, p))
    inputs = np.asarray(npt.inputs)
    params_X = Tuple(np.asarray(x) for x in get_parameters(M, p))

    y = pyt.natural_transport_residual_SVD_solve(inputs, params_old, params, params_X, npt.λ)
    y = Tuple(pyconvert(Array, x) for x in y)
    Y .= typeof(Y)(y)
    
    return Y
end