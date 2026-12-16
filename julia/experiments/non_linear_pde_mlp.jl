using Revise
using Infiltrator
using StableRNGs
using LinearAlgebra
using Manopt
using Manifolds
using ManifoldsBase
using IterativeSolvers
using LinearMaps
using StatsBase
using Dates
using Plots
using Printf
using Interpolations
using RecursiveArrayTools
using StaticArrays
using JLD2
using PythonCall
include("../custom_cg/custom_cg.jl")
include("../heavy_ball/heavy_ball.jl")
include("../neural_network/non_linear_pde_dataset.jl")
include("../neural_network/non_linear_pde.jl")
include("../neural_network/mlp_manifold_helpers.jl")
include("plot_options.jl")

struct RecordMSE <: RecordAction
    recorded_values
    inputs
    targets
end
function RecordMSE(inputs, targets)
    return RecordMSE(Vector{Float64}(), inputs, targets)
end

function (r::RecordMSE)(mp::AbstractManoptProblem, cgs::AbstractManoptSolverState, i)
    if i > 0
        params = get_parameters(get_manifold(mp), cgs.p)
        error = mean((nn_forward(r.inputs, params) .- r.targets) .^ 2)
        push!(r.recorded_values, error)
    end
end

function run_with_initial_value(M, inputs, targets, test_inputs, test_targets, coefficient_name, stepsize_name, max_iter, p0, verbose)
    # stepsize parameters
    min_gradient_clipping_stepsize = 1e-1
    warmup_iterations = 0

    # debug options
    print_every = 10
    stopping_criterion = StopAfterIteration(max_iter)

    pde_sol_targets = solution.(inputs)
    
    # linear system regularization
    λ_reg = 1e-4

    # Armijo parameters
    stop_decreasing_at_step = 10
    contraction_factor = 0.5
    sufficient_decrease = 1e-4
    initial_stepsize = 10.0
    
    # restart threshold
    ε = 0.1

    # Experiments
    # Natural CG
    problem = NonLinearPDEProblem(inputs, targets)
    f = (M, p) -> problem(Val(:Loss), M, p)
    grad_f = (M, X, p) -> problem(Val(:Gradient), M, X, p)
    parametrization_transform! = NonLinearPDEResidualParametrizationTransform(problem)

    retraction_method = default_retraction_method(M)
    vector_transport_method = NaturalProjectionTransport(parametrization_transform!, λ_reg)
    restart_condition = NaturalRestartOnNonSufficientDescent(ε)
    gradient_transform_method = NaturalGradientTransform(parametrization_transform!, λ_reg)
    coefficient = Dict(
        "PRP" => NaturalPolakRibiereCoefficient(parametrization_transform!),
        "FR" => NaturalFletcherReevesCoefficient(),
        "FR-PRP" => HybridCoefficient(NaturalFletcherReevesCoefficient(), NaturalPolakRibiereCoefficient(parametrization_transform!))
    )[coefficient_name]
    stepsize = Dict(
        "GradientClipping" => GradientClippingStepsizeWithWarmup(min_gradient_clipping_stepsize, warmup_iterations),
        "Armijo" => Manopt.ArmijoLinesearchStepsize(M;
            retraction_method=retraction_method,
            contraction_factor=contraction_factor,
            sufficient_decrease=sufficient_decrease,
            stop_increasing_at_step=0,
            stop_decreasing_at_step=stop_decreasing_at_step,
            initial_stepsize=initial_stepsize)
    )[stepsize_name] 
    debug = verbose ? [:Iteration, (:Cost, " F(x): %1.11f | "), (:β, " β: %1.11f | "), (:Stepsize, " Stepsize : %.3e | "), print_every, "\n", :Messages,] : []

    verbose && println("Natural Conjugate Gradient Descent")
    result = custom_conjugate_gradient_descent(
        M,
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
        record=[RecordMSE(inputs, pde_sol_targets) => :MSE, :Cost, :Time],
        evaluation=InplaceEvaluation(),
        return_state=true
    )
    values_ncg = get_record_action(result, :Iteration)

    # quasi NCG
    problem = NonLinearPDEProblem(inputs, targets)
    f = (M, p) -> problem(Val(:Loss), M, p)
    grad_f = (M, X, p) -> problem(Val(:Gradient), M, X, p)

    parametrization_transform! = NonLinearPDEResidualParametrizationTransform(problem)

    retraction_method = ExponentialRetraction()
    vector_transport_method = default_vector_transport_method(M)
    restart_condition = RestartOnNonSufficientDescent(ε)
    gradient_transform_method = NaturalGradientTransform(parametrization_transform!, λ_reg)
    coefficient = Dict(
        "PRP" => PolakRibiereCoefficient(vector_transport_method=vector_transport_method),
        "FR" => FletcherReevesCoefficient(),
        "FR-PRP" => HybridCoefficient(FletcherReevesCoefficient(), PolakRibiereCoefficient(vector_transport_method=vector_transport_method))
    )[coefficient_name]
    stepsize = GradientClippingStepsizeWithWarmup(min_gradient_clipping_stepsize, warmup_iterations)
    debug = verbose ? [:Iteration, (:Cost, " F(x): %1.11f | "), (:β, " β: %1.11f | "), (:Stepsize, " Stepsize : %.3e | "), print_every, "\n", :Messages,] : []

    verbose && println("Conjugate Natural Gradient Descent")
    result = custom_conjugate_gradient_descent(
        M,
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
        record=[RecordMSE(inputs, pde_sol_targets) => :MSE, :Cost, :Time],
        evaluation=InplaceEvaluation(),
        return_state=true
    )
    values_qncg = get_record_action(result, :Iteration)

    # Natural Gradient Descent (no conjugacy)
    problem = NonLinearPDEProblem(inputs, targets)
    f = (M, p) -> problem(Val(:Loss), M, p)
    grad_f = (M, X, p) -> problem(Val(:Gradient), M, X, p)

    parametrization_transform! = NonLinearPDEResidualParametrizationTransform(problem)

    retraction_method = ExponentialRetraction()
    gradient_transform_method = NaturalGradientTransform(parametrization_transform!, λ_reg)
    stepsize = Dict(
        "GradientClipping" => GradientClippingStepsizeWithWarmup(min_gradient_clipping_stepsize, warmup_iterations),
        "Armijo" => Manopt.ArmijoLinesearchStepsize(M;
            retraction_method=retraction_method,
            contraction_factor=contraction_factor,
            sufficient_decrease=sufficient_decrease,
            stop_increasing_at_step=0,
            stop_decreasing_at_step=stop_decreasing_at_step,
            initial_stepsize=initial_stepsize)
    )[stepsize_name] 
    debug = verbose ? [:Iteration, (:Cost, " F(x): %1.11f | "), (:β, " β: %1.11f | "), (:Stepsize, " Stepsize : %.3e | "), print_every, "\n", :Messages,] : []


    verbose && println("Natural Gradient Descent")
    result = custom_conjugate_gradient_descent(
        M,
        f,
        grad_f,
        p0,
        debug=debug,
        retraction_method=retraction_method,
        stopping_criterion=stopping_criterion,
        coefficient=SteepestDescentCoefficient(),
        gradient_transform_method=gradient_transform_method,
        restart_condition=NeverRestart(),
        stepsize=stepsize,
        record=[RecordMSE(inputs, pde_sol_targets) => :MSE, :Cost, :Time],
        evaluation=InplaceEvaluation(),
        return_state=true
    )
    values_ngd = get_record_action(result, :Iteration)

    # Natural Heavy Ball
    problem = NonLinearPDEProblem(inputs, targets)
    f = (M, p) -> problem(Val(:Loss), M, p)
    grad_f = (M, X, p) -> problem(Val(:Gradient), M, X, p)

    parametrization_transform! = NonLinearPDEResidualParametrizationTransform(problem)

    retraction_method = ExponentialRetraction()
    vector_transport_method = NaturalProjectionTransport(parametrization_transform!, λ_reg)
    gradient_transform_method = NaturalGradientTransform(parametrization_transform!, λ_reg)
    coefficient = HeavyBallGradientClippingCoefficient(0.1, 0.5)
    stepsize = Dict(
        "GradientClipping" => Manopt.ConstantStepsize(M, 1.),
        "Armijo" => Manopt.ArmijoLinesearchStepsize(M;
            retraction_method=retraction_method,
            contraction_factor=contraction_factor,
            sufficient_decrease=sufficient_decrease,
            stop_increasing_at_step=0,
            stop_decreasing_at_step=stop_decreasing_at_step,
            initial_stepsize=initial_stepsize)
    )[stepsize_name]
    debug = verbose ? [:Iteration, (:Cost, " F(x): %1.11f | "), (:β, " β: %1.11f | "), (:α, " α: %1.11f | "), (:Stepsize, " Stepsize : %.3e | "), print_every, "\n", :Messages,] : []

    verbose && println("Natural Heavy Ball")
    result = heavy_ball_descent(
        M,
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
        record=[RecordMSE(inputs, pde_sol_targets) => :MSE, :Cost, :Time],
        evaluation=InplaceEvaluation(),
        return_state=true
    )
    values_heavy_ball = get_record_action(result, :Iteration)

    result = Dict(
        "naGD" => values_ngd,
        "naCG" => values_ncg,
        "QnaCG" => values_qncg,
        "naHB" => values_heavy_ball,
    )
    return result
end

function run_linear_pde_experiment(key, num_runs, coefficient_name, stepsize_name, verbose)
    max_iter = 150

    input_dim = 1
    hidden_dim1 = 5
    hidden_dim2 = 5
    output_dim = 1

    # parameter manifold of neural network with two hidden layers
    M = (
        Euclidean(hidden_dim1, input_dim) × Euclidean(hidden_dim1) ×
        Euclidean(hidden_dim2, hidden_dim1) × Euclidean(hidden_dim2) ×
        Euclidean(output_dim, hidden_dim2) × Euclidean(output_dim) ×
        Euclidean(2)
    )

    # create train and test dataset
    inputs, targets = create_non_linear_pde_dataset(1000)
    test_inputs, test_targets = create_non_linear_pde_dataset(10000)

    results = Dict()

    for i in 1:num_runs
        verbose && println("\n\nTest run #$(i)")

        # initial point
        p0 = rand(key, M) .* 1e-0 # random normal

        result = run_with_initial_value(
            M, inputs, targets, test_inputs, test_targets, coefficient_name, stepsize_name, max_iter, p0, verbose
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

function plot_iteration(results, type=:TestError)
    markevery = 10
    ylabel = Dict(:MSE => "MSE (test)", :Accuracy => "accuracy", :Cost => "loss")
    yticks= Dict(:Cost => (10.0 .^ (2:-2:-8)), :MSE => (10.0 .^ (0:-2:-12)))
    ylims= Dict(:Cost => (4e-9, 200), :MSE => (2e-13, 4))
    p = plot(
        ylabel=ylabel[type], 
        yticks=yticks[type],
        ylims=ylims[type],
        xlabel="iteration", yaxis=:log10, minorgrid=true,
    )

    methods = collect(keys(results))
    # Extract TestError
    errors = Dict(method => [record[type] for record in results[method]] for method in methods)

    for (i, method) in enumerate(methods)
        runs = errors[method]

        # Pad each run with last value
        maxlen = maximum(length.(runs))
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
            markeralpha=[i in marker_indices ? 1.0 : 0.0 for i in eachindex(μ)]
        )
    end
    return p
end


function main()
    key = StableRNG(42)

    num_runs = 30
    coefficient_name = "FR"
    stepsize_name = "GradientClipping"
    verbose = true
    result_name = "non_linear_pde_$(num_runs)_$(coefficient_name)"
    results_filename = "results/$(result_name).jld2"

    use_existing = false
    if isfile(results_filename) && use_existing
        @load results_filename results
    else
        results = run_linear_pde_experiment(key, num_runs, coefficient_name, stepsize_name, verbose)
        @save results_filename results
    end

    p_iterations_MSE = plot_iteration(results, :MSE)
    savefig(p_iterations_MSE, "results/$(result_name)_iterations_MSE.pdf")

    p_iterations_loss = plot_iteration(results, :Cost)
    savefig(p_iterations_loss, "results/$(result_name)_iterations_loss.pdf")

    display(p_iterations_loss)
    display(p_iterations_MSE)
    return nothing
end
##
main()