using Revise
using Infiltrator
using StableRNGs
using LinearAlgebra
using LinearMaps
using Manopt
import Manopt: AbstractInitialLinesearchGuess
using Manifolds
using ManifoldsBase
using IterativeSolvers
using LinearMaps
using StatsBase
using Plots
using Tullio
using Printf
using JLD2
include("../tensor_completion/tensor_completion.jl")
include("../tensor_completion/helpers.jl")
include("../heavy_ball/heavy_ball.jl")
include("plot_options.jl")

function run_experiment(
    key, dims, ranks,
    target_vector, target_mask::NTuple{3,Vector{Int64}},
    test_vector, test_mask::NTuple{3,Vector{Int64}},
    initial_point::TuckerPoint,
    coefficient_name,
    max_iter,
    verbose=false,
)
    D = 3

    # define manifolds
    M_TuckerParameters = TuckerParameters{D}(dims, ranks)
    M_Tucker = Tucker(dims, ranks)

    # Armijo parameters
    armijo_max_steps = 10
    contraction_factor = 0.4

    # linear system regularization
    λ_reg = 1e-10

    # prepare initial point on TuckerParameters
    p0_tucker = initial_point
    p0_params = rand(key, M_TuckerParameters)
    p0_params.core .= p0_tucker.hosvd.core
    for i in 1:D
        p0_params.U[i] .= p0_tucker.hosvd.U[i]
    end
    # assert initial points are indeed the same
    _p = p0_params
    @tullio _tmp[n1, n2, n3] := _p.core[r1, r2, r3] * _p.U[1][n1, r1] * _p.U[2][n2, r2] * _p.U[3][n3, r3]
    @assert embed(M_Tucker, p0_tucker) ≈ _tmp

    # common parameters
    print_every = 25
    print_residual = PrintResidualAction(norm(target_vector), print_every)
    debug = verbose ? [:Iteration, print_residual, (:β, " β: %1.11f | "), (:Stepsize, " Stepsize : %.3e | "), print_every, "\n", :Messages, :Stop] : []

    stopping_criterion = StopWhenCostNaN() | StopAfterIteration(max_iter) | StopWhenRelativeResidualLess(1e-12, norm(target_vector))

    # CG on TuckerManifold
    tcs = TensorCompletionStorage(M_Tucker, target_vector, target_mask)
    f = TensorCompletionError(tcs)
    grad_f = TensorCompletionGradient(dims, ranks, target_mask, tcs)

    p0 = allocate(M_Tucker, p0_tucker)
    copyto!(p0, p0_tucker)
    retraction_method = PolarRetraction() # HOSVD
    vector_transport_method = ProjectionTransport()
    restart_condition = RestartOnNonSufficientOrthogonality(0.1)

    coefficient = Dict(
        "PRP" => PolakRibiereCoefficient(vector_transport_method=vector_transport_method),
        "FR" => FletcherReevesCoefficient()
    )[coefficient_name]

    stepsize = Manopt.ArmijoLinesearchStepsize(M_Tucker;
        retraction_method=retraction_method,
        contraction_factor=contraction_factor,
        sufficient_decrease=1e-4,
        stop_increasing_at_step=0,
        stop_decreasing_at_step=armijo_max_steps,
        initial_guess=TensorCompletionArmijoInitialGuess(target_mask, tcs),
    )

    verbose && println("CG on TuckerManifold")
    result_manifold = custom_conjugate_gradient_descent(
        M_Tucker,
        f,
        grad_f,
        p0,
        debug=debug,
        retraction_method=retraction_method,
        coefficient=coefficient,
        vector_transport_method=vector_transport_method,
        restart_condition=restart_condition,
        stopping_criterion=stopping_criterion,
        stepsize=stepsize,
        record=RecordTestResidual(M_Tucker, test_vector, test_mask),
        evaluation=InplaceEvaluation(),
        return_state=true,
    )
    values_geomcg = get_record(result_manifold)

    # naCG on Tucker Parameters
    tcs = TensorCompletionStorage(M_TuckerParameters, target_vector, target_mask)
    f = TensorCompletionError(tcs)
    grad_f = TensorCompletionGradient(dims, ranks, target_mask, tcs)
    p0 = allocate(M_TuckerParameters, p0_params)
    copyto!(p0, p0_params)

    tucker_parametrization_transform! = TuckerParametrizationTransform{Float64,D}(M_TuckerParameters)
    retraction_method = ProjectionRetraction()
    vector_transport_method = NaturalProjectionTransport(tucker_parametrization_transform!, λ_reg)
    restart_condition = NaturalRestartOnNonSufficientOrthogonality(M_TuckerParameters, tucker_parametrization_transform!, 0.1)
    gradient_transform_method = NaturalGradientTransform(tucker_parametrization_transform!, λ_reg)

    coefficient = Dict(
        "PRP" => NaturalPolakRibiereCoefficient(tucker_parametrization_transform!),
        "FR" => NaturalFletcherReevesCoefficient()
    )[coefficient_name]

    stepsize = Manopt.ArmijoLinesearchStepsize(M_TuckerParameters;
        retraction_method=retraction_method,
        contraction_factor=contraction_factor,
        sufficient_decrease=1e-4,
        initial_stepsize=100.,
        stop_increasing_at_step=0,
        stop_decreasing_at_step=armijo_max_steps,
        initial_guess=TensorCompletionArmijoInitialGuess(target_mask, tcs),
    )

    verbose && println("Natural CG on Tucker Parameters")
    result_params = custom_conjugate_gradient_descent(
        M_TuckerParameters,
        f,
        grad_f,
        p0,
        debug=debug,
        retraction_method=retraction_method,
        coefficient=coefficient,
        vector_transport_method=vector_transport_method,
        gradient_transform_method=gradient_transform_method,
        restart_condition=restart_condition,
        stopping_criterion=stopping_criterion,
        stepsize=stepsize,
        record=RecordTestResidual(M_TuckerParameters, test_vector, test_mask),
        evaluation=InplaceEvaluation(),
        return_state=true
    )
    values_nacg = get_record(result_params)

    # quasi natural CG on Tucker Parameters
    tcs = TensorCompletionStorage(M_TuckerParameters, target_vector, target_mask)
    f = TensorCompletionError(tcs)
    grad_f = TensorCompletionGradient(dims, ranks, target_mask, tcs)
    p0 = allocate(M_TuckerParameters, p0_params)
    copyto!(p0, p0_params)

    tucker_parametrization_transform! = TuckerParametrizationTransform{Float64,D}(M_TuckerParameters)
    retraction_method = ProjectionRetraction()
    vector_transport_method = ProjectionTransport()
    restart_condition = RestartOnNonSufficientOrthogonality(0.1)
    gradient_transform_method = NaturalGradientTransform(tucker_parametrization_transform!, λ_reg)

    coefficient = Dict(
        "PRP" => PolakRibiereCoefficient(vector_transport_method=vector_transport_method),
        "FR" => FletcherReevesCoefficient()
    )[coefficient_name]

    stepsize = Manopt.ArmijoLinesearchStepsize(M_TuckerParameters;
        retraction_method=retraction_method,
        contraction_factor=contraction_factor,
        sufficient_decrease=1e-4,
        stop_increasing_at_step=0,
        stop_decreasing_at_step=armijo_max_steps,
        initial_guess=TensorCompletionArmijoInitialGuess(target_mask, tcs),
    )

    verbose && println("QNCG on Tucker Parameters")
    result_manifold = custom_conjugate_gradient_descent(
        M_TuckerParameters,
        f,
        grad_f,
        p0,
        debug=debug,
        retraction_method=retraction_method,
        coefficient=coefficient,
        vector_transport_method=vector_transport_method,
        gradient_transform_method=gradient_transform_method,
        restart_condition=restart_condition,
        stopping_criterion=stopping_criterion,
        stepsize=stepsize,
        record=RecordTestResidual(M_TuckerParameters, test_vector, test_mask),
        evaluation=InplaceEvaluation(),
        return_state=true
    )
    values_qnacg = get_record(result_manifold)

    # Natural Heavy Ball
    tcs = TensorCompletionStorage(M_TuckerParameters, target_vector, target_mask)
    f = TensorCompletionError(tcs)
    grad_f = TensorCompletionGradient(dims, ranks, target_mask, tcs)
    p0 = allocate(M_TuckerParameters, p0_params)
    copyto!(p0, p0_params)

    tucker_parametrization_transform! = TuckerParametrizationTransform{Float64,D}(M_TuckerParameters)
    retraction_method = ProjectionRetraction()
    vector_transport_method = NaturalProjectionTransport(tucker_parametrization_transform!, λ_reg)
    restart_condition = NeverRestart()
    gradient_transform_method = NaturalGradientTransform(tucker_parametrization_transform!, λ_reg)
    coefficient = HeavyBallGradientClippingCoefficient(0.1, 0.5)
    stepsize = Manopt.ArmijoLinesearchStepsize(M_TuckerParameters;
        retraction_method=retraction_method,
        contraction_factor=0.5,
        sufficient_decrease=1e-4,
        stop_increasing_at_step=0,
        stop_decreasing_at_step=armijo_max_steps,
        initial_guess=TensorCompletionArmijoInitialGuess(target_mask, tcs),
    )

    result_heavy_ball = heavy_ball_descent(
        M_TuckerParameters,
        f,
        grad_f,
        p0,
        debug=debug,
        retraction_method=retraction_method,
        coefficient=coefficient,
        vector_transport_method=vector_transport_method,
        gradient_transform_method=gradient_transform_method,
        stopping_criterion=stopping_criterion,
        stepsize=stepsize,
        record=RecordTestResidual(M_TuckerParameters, test_vector, test_mask),
        evaluation=InplaceEvaluation(),
        return_state=true
    )
    values_heavy_ball = get_record(result_heavy_ball)

    result = Dict(
        "geomCG" => values_geomcg,
        "naCG" => values_nacg,
        "QnaCG" => values_qnacg,
        "naHB" => values_heavy_ball,
    )
    return result
end

function run_randomized_experiment(key, sampling_percentage, num_runs, coefficient_name, κ, verbose)
    max_iter = 90
    dims = (100, 100, 100)
    ranks = (5, 5, 5)
    num_entries = Int(floor(sampling_percentage * prod(dims)))

    σ_min = 1/κ

    results = Dict()

    for i in 1:num_runs
        verbose && println("\n\nTest run #$(i)")

        # random target point
        target_tucker_point = random_tensor_with_one_mode_singular_values(key, dims, ranks, σ_min)
        dense_target = embed(Tucker(dims, ranks), target_tucker_point)

        # target and test mask
        target_mask_indices = sort(shuffle(key, 1:prod(dims))[1:num_entries])
        cartesian_target_mask_indices = CartesianIndices(dims)[target_mask_indices]
        target_mask = ntuple(k -> [cartesian_target_mask_indices[i][k] for i in 1:num_entries], 3)

        test_mask_indices = sort(shuffle(key, 1:prod(dims))[1:num_entries])
        cartesian_test_mask_indices = CartesianIndices(dims)[test_mask_indices]
        test_mask = ntuple(k -> [cartesian_test_mask_indices[i][k] for i in 1:num_entries], 3)

        # create target and test vectors
        target_vector = dense_target[target_mask_indices]
        test_vector = dense_target[test_mask_indices]

        #  # initial_point: HOSVD approximation of observed entries
        target_mask_indices_complement = CartesianIndices(dims)[setdiff(eachindex(1:length(dense_target)), target_mask_indices)]
        dense_target[target_mask_indices_complement] .= 0
        initial_point = TuckerPoint(dense_target, ranks)

        result = run_experiment(
            key, dims, ranks,
            target_vector, target_mask,
            test_vector, test_mask,
            initial_point, coefficient_name,
            max_iter, verbose
        )
        for key in keys(result)
            if key ∉ keys(results)
                results[key] = []
            end
            push!(results[key], result[key])
        end
    end
    return results
end

function create_result_plot(results)
    markevery=10
    p = plot(yscale=:log10,
        xlabel="iteration",
        minorgrid=false,
        ylabel="relative error on test set",
        legend=:right,
        yticks=(10.0 .^ (0:-2:-12)),
        ylims=(1e-13, 5))
    sortby(x) = Dict("naCG" => 1, "QnaCG" => 2, "naHB" => 3, "geomCG" => 4)[x]
    methods = sort(collect(keys(results)), by=sortby )

    for (i, method) in enumerate(methods)
        runs = results[method]
        maxlen = maximum(length.(runs))

        # Pad each run with last value
        padded = [vcat(r, fill(last(r), maxlen - length(r))) for r in runs]
        R = reduce(hcat, padded)
        println("Method $(method) nan runs: $(sum([any(isnan.(r)) for r in eachcol(R)]))")
        R = replace(R, NaN => Inf)

        μ = vec(median(R, dims=2))

        c = method_plot_options[method]["color"]
        marker_indices = 1:markevery:length(μ)

        plot!(p, μ;
            label=method,
            linecolor=c,
            linewidth=1.3,
            marker=method_plot_options[method]["marker"],
            markersize=5,
            markercolor=c,
            markerstrokecolor=c,
            markeralpha = [i in marker_indices ? 1.0 : 0.0 for i in eachindex(μ)]
        )
    end
    return p
end

function main()
    key = StableRNG(42)

    sampling_percentage = 0.1
    κ = 1e5
    num_runs = 100
    coefficient_names = ["PRP", "FR"]
    verbose = true
    reuse_old_results = true
    for coefficient_name in coefficient_names
        result_name = "tensor_completion_exponential_decay_$(κ)_$(sampling_percentage)_$(num_runs)_$(coefficient_name)"
        results_filename = "results/$(result_name).jld2"
        
        if reuse_old_results && isfile(results_filename)
            @load results_filename results
        else
            results = run_randomized_experiment(key, sampling_percentage, num_runs, coefficient_name, κ, verbose)
            @save results_filename results
        end

        p = create_result_plot(results)
        savefig(p, "results/$(result_name).pdf")
        display(p)
    end
end
##
main()