mutable struct CustomConjugateGradientDescentState{
    P,
    T,
    F,
    TStepsize<:Stepsize,
    TStop<:StoppingCriterion,
    TCoeff<:DirectionUpdateRuleStorage,
    TRC<:AbstractRestartCondition,
    TRetr<:AbstractRetractionMethod,
    VTM<:AbstractVectorTransportMethod,
    GTM<:AbstractGradientTransformMethod,
} <: AbstractGradientSolverState
    p::P
    p_old::P
    X::T
    tX_old::T
    tX::T
    δ_old::T
    δ::T
    β::F
    coefficient::TCoeff
    restart_condition::TRC
    stepsize::TStepsize
    stop::TStop
    retraction_method::TRetr
    vector_transport_method::VTM
    gradient_transform_method::GTM
    function CustomConjugateGradientDescentState(
        M::AbstractManifold,
        p::P,
        sC::TsC,
        s::TStep,
        dC::DirectionUpdateRule,
        res_cond::TRC=NeverRestart(),
        retr::TRetr=default_retraction_method(M, typeof(p)),
        vtr::VTM=default_vector_transport_method(M),
        gradient_transform_method::GTM=IdentityGradientTransform(),
        initial_gradient::T=zero_vector(M, p),
    ) where {
        P,
        T,
        TsC<:StoppingCriterion,
        TStep<:Stepsize,
        TRC<:AbstractRestartCondition,
        TRetr<:AbstractRetractionMethod,
        VTM<:AbstractVectorTransportMethod,
        GTM<:AbstractGradientTransformMethod,
    }
        coef = DirectionUpdateRuleStorage(M, dC; p_init=p, X_init=initial_gradient)
        βT = allocate_result_type(M, CustomConjugateGradientDescentState, (p, initial_gradient))
        cgs = new{P,T,βT,TStep,TsC,typeof(coef),TRC,TRetr,VTM,GTM}()
        cgs.p = p
        cgs.p_old = copy(M, p)
        cgs.X = initial_gradient
        cgs.tX_old = copy(M, initial_gradient)
        cgs.tX = copy(M, initial_gradient)
        cgs.δ = copy(M, p, initial_gradient)
        cgs.δ_old = copy(M, p, initial_gradient)
        cgs.stop = sC
        cgs.retraction_method = retr
        cgs.stepsize = s
        cgs.coefficient = coef
        cgs.restart_condition = res_cond
        cgs.vector_transport_method = vtr
        cgs.β = zero(βT)
        cgs.gradient_transform_method = gradient_transform_method
        return cgs
    end
end

function CustomConjugateGradientDescentState(
    M::AbstractManifold;
    p::P=rand(M),
    coefficient::Union{DirectionUpdateRule,ManifoldDefaultsFactory}=ConjugateDescentCoefficient(),
    restart_condition::TRC=NeverRestart(),
    retraction_method::TRetr=default_retraction_method(M, typeof(p)),
    stepsize::TStep=default_stepsize(
        M, CustomConjugateGradientDescentState; retraction_method=retraction_method
    ),
    stopping_criterion::TsC=StopAfterIteration(500) | StopWhenGradientNormLess(1.0e-8),
    vector_transport_method::VTM=default_vector_transport_method(M, typeof(p)),
    gradient_transform_method::GTM=IdentityGradientTransform(),
    initial_gradient::T=zero_vector(M, p),
) where {
    P,
    T,
    TsC<:StoppingCriterion,
    TStep<:Stepsize,
    TRC<:AbstractRestartCondition,
    TRetr<:AbstractRetractionMethod,
    VTM<:AbstractVectorTransportMethod,
    GTM<:AbstractGradientTransformMethod,
}
    return CustomConjugateGradientDescentState(
        M,
        p,
        stopping_criterion,
        stepsize,
        _produce_type(coefficient, M),
        restart_condition,
        retraction_method,
        vector_transport_method,
        gradient_transform_method,
        initial_gradient,
    )
end

function get_message(cgs::CustomConjugateGradientDescentState)
    # for now only step size is quipped with messages
    return get_message(cgs.stepsize)
end

function get_gradient(cgs::CustomConjugateGradientDescentState)
    return cgs.X
end


# make restart rules callable with new state
function (corr::RestartOnNonDescent)(
    amp::AbstractManoptProblem, cgs::CustomConjugateGradientDescentState, k
)
    return get_differential(amp, cgs.p, cgs.δ; gradient=cgs.X, evaluated=true) >= 0
end

function (corr::NeverRestart)(
    amp::AbstractManoptProblem, cgs::CustomConjugateGradientDescentState, k
)
    return false
end

struct RestartOnNonSufficientDescent{F<:Real} <: AbstractRestartCondition
    κ::F
end
function (corr::RestartOnNonSufficientDescent)(
    amp::AbstractManoptProblem, cgs::CustomConjugateGradientDescentState, k
)
    return (
        get_differential(amp, cgs.p, cgs.δ; gradient=cgs.X, evaluated=true) >
        -corr.κ * get_differential(amp, cgs.p, cgs.X; gradient=cgs.X, evaluated=true)
    )
end

struct RestartOnNonSufficientAngle{F<:Real} <: AbstractRestartCondition
    κ::F
end
function (corr::RestartOnNonSufficientAngle)(
    amp::AbstractManoptProblem, cgs::CustomConjugateGradientDescentState, k
)   
    num = get_differential(amp, cgs.p, cgs.δ; gradient=cgs.X, evaluated=true)
    den = sqrt(get_differential(amp, cgs.p, cgs.X; gradient=cgs.X, evaluated=true) * get_differential(amp, cgs.p, cgs.δ; gradient=cgs.δ, evaluated=true))
    cos_angle = -num / den
    return cos_angle ≤ corr.κ
end


struct RestartOnNonSufficientOrthogonality{F<:Real} <: AbstractRestartCondition
    κ::F
end
function (corr::RestartOnNonSufficientOrthogonality)(
    amp::AbstractManoptProblem, cgs::CustomConjugateGradientDescentState, k
)
    M = get_manifold(amp)
    vector_transport_to!(M, cgs.tX_old, cgs.p_old, cgs.tX_old, cgs.p, cgs.vector_transport_method)
    return (
        get_differential(amp, cgs.p, cgs.tX_old; gradient=cgs.X, evaluated=true) / get_differential(amp, cgs.p, cgs.X; gradient=cgs.X, evaluated=true)
        >=
        corr.κ
    )
end