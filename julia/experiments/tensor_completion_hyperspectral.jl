using StableRNGs
using LinearAlgebra
using Manopt
import Manopt: AbstractInitialLinesearchGuess
using Manifolds
using ManifoldsBase
using IterativeSolvers
using LinearMaps
using Plots
using Tullio
using MAT
using Printf
using ImageTransformations
include("../tensor_completion/tensor_completion.jl")
include("../tensor_completion/rank_adaptive.jl")
include("../tensor_completion/helpers.jl")


function nrmse(p::Union{TuckerPoint,TuckerParameterPoint}, targetᶜ::Vector{Float64}, targetᶜ_mask::NTuple{3,Vector{Int64}})
    v = Vector{Float64}(undef, length(targetᶜ))
    masked_contract!(v, p, targetᶜ_mask)

    v .-= targetᶜ
    v .^= 2
    err = sqrt(sum(v))

    min_t, max_t = extrema(targetᶜ)
    return err / ((max_t - min_t) * sqrt(length(targetᶜ)))
end

function run_hyperspectral_experiment(key, data_path, max_ranks, sampling_percentage, coefficient_name, verbose=false)
    D = 3
    initial_ranks = (1, 1, 1)
    result = Dict()

    # load data from file
    data = matread(data_path)["reflectances"]

    # reduce image size through bilinear interpolation for each channel
    channels = size(data)[3]
    dims = (203, 268, 33)
    target = zeros(dims...)
    for i in 1:channels
        target[:, :, i] .= imresize(data[:, :, i], dims[1:2])
    end

    # target masking
    num_target_entries = Int(floor(sampling_percentage * prod(dims)))

    target_mask_indices = sort(shuffle(key, 1:prod(dims))[1:num_target_entries])
    targetᶜ_mask_indices = setdiff(1:prod(dims), target_mask_indices)

    targetᶜ = target[targetᶜ_mask_indices]
    target = target[target_mask_indices]

    # target mask
    cartesian_target_mask_indices = CartesianIndices(dims)[target_mask_indices]
    target_mask = ntuple(k -> [cartesian_target_mask_indices[i][k] for i in 1:length(target)], D)

    cartesian_targetᶜ_mask_indices = CartesianIndices(dims)[targetᶜ_mask_indices]
    targetᶜ_mask = ntuple(k -> [cartesian_targetᶜ_mask_indices[i][k] for i in 1:length(targetᶜ)], D)

    # random rank (1, 1, 1) initial points
    M_Tucker = Tucker(dims, initial_ranks)
    M_TuckerParams = TuckerParameters(dims, initial_ranks)

    initial_point_tucker = random_uniform_tensor(key, dims, initial_ranks)
    initial_point_params = rand(key, M_TuckerParams)
    initial_point_params.core .= initial_point_tucker.hosvd.core
    for i in 1:D
        initial_point_params.U[i] .= initial_point_tucker.hosvd.U[i]
    end
    _orthogonalize!(initial_point_params)

    # assert initial points describe the same point on the manifold
    _p = initial_point_params
    @tullio _tmp[n1, n2, n3] := _p.core[r1, r2, r3] * _p.U[1][n1, r1] * _p.U[2][n2, r2] * _p.U[3][n3, r3]
    @assert embed(M_Tucker, initial_point_tucker) ≈ _tmp

    # common parameters
    armijo_max_steps = 10
    contraction_factor = 0.4

    # linear system regularization
    λ_reg = 1e-10

    print_every = 3
    print_residual = PrintResidualAction(norm(target), print_every)
    debug = verbose ? [:Iteration, print_residual, (:β, " β: %1.11f | "), print_every, "\n", :Stop] : []

    # CG on TuckerManifold
    retraction_method = PolarRetraction() # standard HOSVD
    vector_transport_method = ProjectionTransport()
    restart_condition = RestartOnNonSufficientOrthogonality(0.1)
    coefficient = Dict(
        "PRP" => PolakRibiereCoefficient(vector_transport_method=vector_transport_method),
        "FR" => FletcherReevesCoefficient()
    )[coefficient_name]

    function tucker_cg(M::Tucker, p::TuckerPoint, stopping_criterion)
        dims, ranks = Manifolds.get_parameter(M.size)

        tcs = TensorCompletionStorage(M, target, target_mask)
        f = TensorCompletionError(tcs)
        grad_f = TensorCompletionGradient(dims, ranks, target_mask, tcs)
        initial_guess = TensorCompletionArmijoInitialGuess(target_mask, tcs)

        stepsize = Manopt.ArmijoLinesearchStepsize(M;
            retraction_method=retraction_method,
            contraction_factor=contraction_factor,
            sufficient_decrease=1e-4,
            stop_increasing_at_step=0,
            stop_decreasing_at_step=armijo_max_steps,
            initial_guess=initial_guess,
        )
        return custom_conjugate_gradient_descent(
            M,
            f,
            grad_f,
            p,
            retraction_method=retraction_method,
            coefficient=coefficient,
            vector_transport_method=vector_transport_method,
            restart_condition=restart_condition,
            stopping_criterion=stopping_criterion,
            stepsize=stepsize,
            evaluation=InplaceEvaluation(),
            debug=debug
        )
    end
    verbose && println("geomCG on Tucker")
    t = time()
    p_opt = adaptive_tucker(key, Tucker, dims, initial_ranks, tucker_cg, initial_point_tucker, max_ranks, verbose)
    t = time() - t
    e = nrmse(p_opt, targetᶜ, targetᶜ_mask)
    result["geomCG"] = (e , t)
    verbose && println("NRMSE: $(e)\n", "Time taken: $(t)")

    # Natural CG on Tucker Parameters
    retraction_method = ProjectionRetraction()

    function natural_cg(M::TuckerParameters, p::TuckerParameterPoint, stopping_criterion)
        dims, ranks = M.size, M.ranks
        tucker_parametrization_transform! = TuckerParametrizationTransform{Float64,3}(M)
        restart_condition = NaturalRestartOnNonSufficientOrthogonality(M, tucker_parametrization_transform!, 0.1)
        vector_transport_method = NaturalProjectionTransport(tucker_parametrization_transform!, λ_reg)
        gradient_transform_method = NaturalGradientTransform(tucker_parametrization_transform!, λ_reg)
        coefficient = Dict(
            "PRP" => NaturalPolakRibiereCoefficient(tucker_parametrization_transform!),
            "FR" => NaturalFletcherReevesCoefficient()
        )[coefficient_name]

        tcs = TensorCompletionStorage(M, target, target_mask)
        f = TensorCompletionError(tcs)
        grad_f = TensorCompletionGradient(dims, ranks, target_mask, tcs)
        initial_guess = TensorCompletionArmijoInitialGuess(target_mask, tcs)
        stepsize = Manopt.ArmijoLinesearchStepsize(M;
            retraction_method=retraction_method,
            contraction_factor=contraction_factor,
            sufficient_decrease=1e-4,
            stop_increasing_at_step=0,
            stop_decreasing_at_step=armijo_max_steps,
            initial_guess=initial_guess,
        )
        return custom_conjugate_gradient_descent(
            M,
            f,
            grad_f,
            p,
            retraction_method=retraction_method,
            coefficient=coefficient,
            vector_transport_method=vector_transport_method,
            gradient_transform_method=gradient_transform_method,
            restart_condition=restart_condition,
            stopping_criterion=stopping_criterion,
            stepsize=stepsize,
            evaluation=InplaceEvaluation(),
            debug=debug
        )
    end
    verbose && println("naCG")
    t = time()
    p_opt = adaptive_tucker(key, TuckerParameters, dims, initial_ranks, natural_cg, initial_point_params, max_ranks, verbose)
    t = time() - t
    e = nrmse(p_opt, targetᶜ, targetᶜ_mask)
    result["naCG"] = (e , t)
    verbose && println("NRMSE: $(e)\n", "Time taken: $(t)")


    # quasi-natural CG on Tucker Parameters    
    retraction_method = ProjectionRetraction()
    vector_transport_method = ProjectionTransport()
    restart_condition = RestartOnNonSufficientOrthogonality(0.1)
    coefficient = Dict(
        "PRP" => PolakRibiereCoefficient(vector_transport_method=vector_transport_method),
        "FR" => FletcherReevesCoefficient()
    )[coefficient_name]

    function quasi_natural_conjugate_gradient(M::TuckerParameters, p::TuckerParameterPoint, stopping_criterion)
        dims, ranks = M.size, M.ranks

        tcs = TensorCompletionStorage(M, target, target_mask)
        f = TensorCompletionError(tcs)
        grad_f = TensorCompletionGradient(dims, ranks, target_mask, tcs)
        initial_guess = TensorCompletionArmijoInitialGuess(target_mask, tcs)

        tucker_parametrization_transform! = TuckerParametrizationTransform{Float64,3}(M)
        gradient_transform_method = NaturalGradientTransform(tucker_parametrization_transform!, λ_reg)

        stepsize = Manopt.ArmijoLinesearchStepsize(M;
            retraction_method=retraction_method,
            contraction_factor=contraction_factor,
            sufficient_decrease=1e-4,
            stop_increasing_at_step=0,
            stop_decreasing_at_step=armijo_max_steps,
            initial_guess=initial_guess,
        )
        return custom_conjugate_gradient_descent(
            M,
            f,
            grad_f,
            p,
            retraction_method=retraction_method,
            coefficient=coefficient,
            vector_transport_method=vector_transport_method,
            gradient_transform_method=gradient_transform_method,
            restart_condition=restart_condition,
            stopping_criterion=stopping_criterion,
            stepsize=stepsize,
            evaluation=InplaceEvaluation(),
            debug=debug
        )
    end
    verbose && println("QnaCG")
    t = time()
    p_opt = adaptive_tucker(key, TuckerParameters, dims, initial_ranks, quasi_natural_conjugate_gradient, initial_point_params, max_ranks, verbose)
    t = time() - t
    e = nrmse(p_opt, targetᶜ, targetᶜ_mask)
    result["QnaCG"] = (e , t)
    verbose && println("NRMSE: $(e)\n", "Time taken: $(t)")


    return result
end

function to_latex_table(max_ranks, coefficient_name, r1::Dict, r3::Dict, r5::Dict)
    methods = collect(keys(r1))

    order = Dict('g' => 1, 'n' => 2, 'Q' => 3)
    sort!(methods, by=s -> order[first(s)])

    println()
    for method in methods
        nrmse1, time1 = r1[method]
        nrmse3, time3 = r3[method]
        nrmse5, time5 = r5[method]

        time1 /= 1e2
        time3 /= 1e2
        time5 /= 1e2
        
        println(
            method, "-", coefficient_name, "(", join(max_ranks, ","), ")",  " & ",
            @sprintf("%.3f", nrmse1), " & ", @sprintf("%.2f", time1), " & ",
            @sprintf("%.3f", nrmse3), " & ", @sprintf("%.2f", time3), " & ",
            @sprintf("%.3f", nrmse5), " & ", @sprintf("%.2f", time5),
            " \\\\"
        )
    end
    println()
end

function main()
    key = StableRNG(42)
    data_path = "data/ref_ribeira1bbb_reg1.mat"
    verbose = true

    # warmup
    run_hyperspectral_experiment(key, data_path, (15, 15, 6), 0.1, "FR", verbose)

    # timed expeiments
    max_ranks = (15, 15, 6)
    println("Max. ranks $(max_ranks)")
    # println("FletcherReeves")
    coefficient_name = "FR"
    r1_15 = run_hyperspectral_experiment(key, data_path, max_ranks, 0.1, coefficient_name, verbose)
    r3_15 = run_hyperspectral_experiment(key, data_path, max_ranks, 0.3, coefficient_name, verbose)
    r5_15 = run_hyperspectral_experiment(key, data_path, max_ranks, 0.5, coefficient_name, verbose)
    to_latex_table(max_ranks, coefficient_name, r1_15, r3_15, r5_15)
    
    println("PolakRibiere")
    coefficient_name = "PRP"
    r1_15 = run_hyperspectral_experiment(key, data_path, max_ranks, 0.1, coefficient_name, verbose)
    r3_15 = run_hyperspectral_experiment(key, data_path, max_ranks, 0.3, coefficient_name, verbose)
    r5_15 = run_hyperspectral_experiment(key, data_path, max_ranks, 0.5, coefficient_name, verbose)
    to_latex_table(max_ranks, coefficient_name, r1_15, r3_15, r5_15)
    print(r1_15)
end
##
main()