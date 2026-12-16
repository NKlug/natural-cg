using Manopt
import Manopt: DirectionUpdateRuleStorage, ManifoldDefaultsFactory, PointStorageKey, VectorStorageKey

struct NaturalFletcherReevesCoefficientRule <: Manopt.DirectionUpdateRule
end

Manopt.update_rule_storage_points(::NaturalFletcherReevesCoefficientRule) = Tuple{:Iterate}
Manopt.update_rule_storage_vectors(::NaturalFletcherReevesCoefficientRule) = Tuple{:Gradient,:tX}

function (u::DirectionUpdateRuleStorage{NaturalFletcherReevesCoefficientRule})(
    amp::AbstractManoptProblem, cgs::CustomConjugateGradientDescentState, i
)
    if !has_storage(u.storage, PointStorageKey(:Iterate)) ||
       !has_storage(u.storage, VectorStorageKey(:Gradient)) ||
       !has_storage(u.storage, VectorStorageKey(:tX))
        update_storage!(u.storage, amp, cgs) # if not given store current as old
    end
    p_old = get_storage(u.storage, PointStorageKey(:Iterate))
    X_old = get_storage(u.storage, VectorStorageKey(:Gradient))
    tX_old = get_storage(u.storage, VectorStorageKey(:tX))

    nominator = get_differential(amp, cgs.p, cgs.tX; gradient=cgs.X, evaluated=true)
    denominator = get_differential(amp, p_old, tX_old; gradient=X_old, evaluated=true)
    coeff = nominator / denominator

    update_storage!(u.storage, amp, cgs)
    return coeff
end

function show(io::IO, ::NaturalFletcherReevesCoefficientRule)
    return print(io, "Manopt.NaturalFletcherReevesCoefficientRule()")
end

function NaturalFletcherReevesCoefficient()
    return ManifoldDefaultsFactory(
        NaturalFletcherReevesCoefficientRule; requires_manifold=false
    )
end


struct NaturalPolakRibiereCoefficientRule <: Manopt.DirectionUpdateRule
    parametrization_transform!
end

Manopt.update_rule_storage_points(::NaturalPolakRibiereCoefficientRule) = Tuple{:Iterate}
Manopt.update_rule_storage_vectors(::NaturalPolakRibiereCoefficientRule) = Tuple{:Gradient,:tX}

function (u::DirectionUpdateRuleStorage{NaturalPolakRibiereCoefficientRule})(
    amp::AbstractManoptProblem, cgs::CustomConjugateGradientDescentState, i
)
    if !has_storage(u.storage, PointStorageKey(:Iterate)) ||
       !has_storage(u.storage, VectorStorageKey(:Gradient)) ||
       !has_storage(u.storage, VectorStorageKey(:tX))
        update_storage!(u.storage, amp, cgs) # if not given store current as old
    end
    p_old = get_storage(u.storage, PointStorageKey(:Iterate))
    X_old = get_storage(u.storage, VectorStorageKey(:Gradient))
    tX_old = get_storage(u.storage, VectorStorageKey(:tX))
    M = get_manifold(amp)

    diff = allocate(cgs.tX)
    diff = u.coefficient.parametrization_transform!(M, diff, cgs.p, p_old, tX_old)
    diff .-= cgs.X
    nominator = -get_differential(amp, cgs.p, diff; gradient=cgs.tX, evaluated=true)
    
    denominator = get_differential(amp, p_old, tX_old; gradient=X_old, evaluated=true)
    coeff = nominator / denominator
    update_storage!(u.storage, amp, cgs)
    return max(zero(coeff), coeff)
end

function show(io::IO, ::NaturalPolakRibiereCoefficientRule)
    return print(io, "Manopt.NaturalPolakRibiereCoefficient()")
end

function NaturalPolakRibiereCoefficient(parametrization_transform!)
    return ManifoldDefaultsFactory(
        NaturalPolakRibiereCoefficientRule, parametrization_transform!; requires_manifold=false
    )
end
