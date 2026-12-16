function default_stepsize(
        M::AbstractManifold,
        ::Type{<:HeavyBallDescentState};
        retraction_method = default_retraction_method(M),
    )
    # take a default with a slightly defensive initial step size.
    return ArmijoLinesearch(
        M; retraction_method = retraction_method, initial_stepsize = 1.0
    )
end

function show(io::IO, cgds::HeavyBallDescentState)
    i = get_count(cgds, :Iterations)
    Iter = (i > 0) ? "After $i iterations\n" : ""
    Conv = indicates_convergence(cgds.stop) ? "Yes" : "No"
    s = """
    # Solver state for `Manopt.jl`s Conjugate Gradient Descent Solver
    $Iter
    ## Parameters
    * heavy ball coefficient: $(cgds.coefficient) (last α=$(cgds.α), last β=$(cgds.β))
    * retraction method: $(cgds.retraction_method)
    * vector transport method: $(cgds.vector_transport_method)
    * gradient transform method: $(cgds.gradient_transform_method)

    ## Stepsize
    $(cgds.stepsize)

    ## Stopping criterion

    $(status_summary(cgds.stop))
    This indicates convergence: $Conv"""
    return print(io, s)
end

function heavy_ball_descent(M::AbstractManifold, f, grad_f; kwargs...)
    return heavy_ball_descent(M, f, grad_f, rand(M); kwargs...)
end
function heavy_ball_descent(
        M::AbstractManifold, f::TF, grad_f::TDF, p;
        differential = missing, evaluation = AllocatingEvaluation(), kwargs...,
    ) where {TF, TDF}
    p_ = maybe_wrap_variable(p)
    mgo = ManifoldGradientObjective(
        f, grad_f; differential = differential, evaluation = evaluation, p = p
    )
    rs = heavy_ball_descent(M, mgo, p_; evaluation = evaluation, kwargs...)
    return maybe_unwrap_variable(p, rs)
end
function heavy_ball_descent(
        M::AbstractManifold, mgo::O, p = rand(M); kwargs...
    ) where {O <: Union{AbstractManifoldFirstOrderObjective, AbstractDecoratedManifoldObjective}}
    q = copy(M, p)
    return heavy_ball_descent!(M, mgo, q; kwargs...)
end
calls_with_kwargs(::typeof(heavy_ball_descent)) = (heavy_ball_descent!,)

function heavy_ball_descent!(
        M::AbstractManifold,
        f::TF,
        grad_f::TDF,
        p;
        differential = nothing,
        evaluation::AbstractEvaluationType = AllocatingEvaluation(),
        kwargs...,
    ) where {TF, TDF}
    mgo = ManifoldGradientObjective(
        f, grad_f; differential = differential, evaluation = evaluation
    )
    return heavy_ball_descent!(M, mgo, p; kwargs...)
end

function heavy_ball_descent!(
        M::AbstractManifold,
        mgo::O,
        p;
        coefficient::Union{DirectionUpdateRule, ManifoldDefaultsFactory},
        retraction_method::AbstractRetractionMethod = default_retraction_method(M, typeof(p)),
        stepsize::Union{Stepsize, ManifoldDefaultsFactory} = default_stepsize(
            M, HeavyBallDescentState; retraction_method = retraction_method
        ),
        stopping_criterion::StoppingCriterion = StopAfterIteration(500) |
            StopWhenGradientNormLess(1.0e-8),
        vector_transport_method = default_vector_transport_method(M, typeof(p)),
        gradient_transform_method::AbstractGradientTransformMethod = IdentityGradientTransform(),
        initial_gradient = zero_vector(M, p),
        kwargs...,
    ) where {O <: Union{AbstractManifoldFirstOrderObjective, AbstractDecoratedManifoldObjective}}
    dmgo = decorate_objective!(M, mgo; kwargs...)
    dmp = DefaultManoptProblem(M, dmgo)
    cgs = HeavyBallDescentState(
        M;
        p = p,
        stopping_criterion = stopping_criterion,
        stepsize = _produce_type(stepsize, M, p),
        coefficient = _produce_type(coefficient, M, p),
        retraction_method = retraction_method,
        vector_transport_method = vector_transport_method,
        initial_gradient = initial_gradient,
        gradient_transform_method = gradient_transform_method,
    )
    dcgs = decorate_state!(cgs; kwargs...)
    solve!(dmp, dcgs)
    return get_solver_return(get_objective(dmp), dcgs)
end

calls_with_kwargs(::typeof(heavy_ball_descent!)) = (decorate_objective!, decorate_state!)

function Manopt.initialize_solver!(amp::AbstractManoptProblem, cgs::HeavyBallDescentState)
    cgs.X = get_gradient(amp, cgs.p)
    transform_gradient!(get_manifold(amp), cgs.tX, cgs.p, cgs.X, cgs.gradient_transform_method)
    cgs.δ = -copy(get_manifold(amp), cgs.p, cgs.tX)
    # remember the first gradient in coefficient calculation
    cgs.α, cgs.β = cgs.coefficient(amp, cgs, 1, 0)
    cgs.β = 0.0
    cgs.δ .*= cgs.α
    return cgs
end

function Manopt.step_solver!(amp::AbstractManoptProblem, cgs::HeavyBallDescentState, k)
    M = get_manifold(amp)
    copyto!(M, cgs.p_old, cgs.p)
    current_stepsize = get_stepsize(amp, cgs, k, cgs.δ; gradient = cgs.X)
    ManifoldsBase.retract_fused!(
        M, cgs.p, cgs.p, cgs.δ, current_stepsize, cgs.retraction_method
    )
    get_gradient!(amp, cgs.X, cgs.p)
    transform_gradient!(M, cgs.tX, cgs.p, cgs.X, cgs.gradient_transform_method)
    vector_transport_to!(M, cgs.δ, cgs.p_old, cgs.δ, cgs.p, cgs.vector_transport_method)
    cgs.α, cgs.β = cgs.coefficient(amp, cgs, current_stepsize, k)
    cgs.tX .*= cgs.α
    cgs.δ .*= cgs.β
    cgs.δ .-= cgs.tX
    return cgs
end
