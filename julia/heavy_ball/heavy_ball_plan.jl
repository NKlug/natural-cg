mutable struct HeavyBallDescentState{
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
    tX::T
    δ::T
    α::F
    β::F
    coefficient::TCoeff
    restart_condition::TRC
    stepsize::TStepsize
    stop::TStop
    retraction_method::TRetr
    vector_transport_method::VTM
    gradient_transform_method::GTM
    function HeavyBallDescentState(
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
        βT = allocate_result_type(M, HeavyBallDescentState, (p, initial_gradient))
        cgs = new{P,T,βT,TStep,TsC,typeof(coef),TRC,TRetr,VTM,GTM}()
        cgs.p = p
        cgs.p_old = copy(M, p)
        cgs.X = initial_gradient
        cgs.tX = copy(M, initial_gradient)
        cgs.δ = copy(M, p, initial_gradient)
        cgs.stop = sC
        cgs.retraction_method = retr
        cgs.stepsize = s
        cgs.coefficient = coef
        cgs.restart_condition = res_cond
        cgs.vector_transport_method = vtr
        cgs.β = zero(βT)
        cgs.α = zero(βT)
        cgs.gradient_transform_method = gradient_transform_method
        return cgs
    end
end

function HeavyBallDescentState(
    M::AbstractManifold;
    p::P=rand(M),
    coefficient::Union{DirectionUpdateRule,ManifoldDefaultsFactory}=HeavyBallGradientClippingCoefficient(0.1, 0.5),
    restart_condition::TRC=NeverRestart(),
    retraction_method::TRetr=default_retraction_method(M, typeof(p)),
    stepsize::TStep=default_stepsize(
        M, HeavyBallDescentState; retraction_method=retraction_method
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
    return HeavyBallDescentState(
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

function get_message(cgs::HeavyBallDescentState)
    # for now only step size is quipped with messages
    return get_message(cgs.stepsize)
end

function get_gradient(cgs::HeavyBallDescentState)
    return cgs.X
end

