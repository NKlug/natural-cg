using Revise
using Infiltrator
using Random
using LinearAlgebra
using LinearMaps
using Manopt
import Manopt: AbstractInitialLinesearchGuess
using Manifolds
using IterativeSolvers
using Plots
using JLD2
using StableRNGs
gr()

include("../custom_cg/custom_cg.jl")
include("../generalized_rayleigh_quotient/generalized_rayleigh_quotient.jl")
include("../generalized_rayleigh_quotient/helpers.jl")
include("plot_options.jl")

function run_experiment(
    n, A, sqrt_B_inv, p0,
    solution,
    coefficient_name,
    max_iter,
    verbose=false,
)
    # define manifolds
    M = Sphere(n-1)

    # Armijo parameters
    stop_decreasing_at_step = 10
    contraction_factor = 0.4
    sufficient_decrease = 1e-4
    initial_guess = RayleighQuotientArmijoInitialGuess(A, sqrt_B_inv)

    # linear system regularization
    λ_reg = 1e-4

    # problem definition
    f = RayleighQuotientError(A, sqrt_B_inv)
    grad_f = RayleighQuotientGradient(A, sqrt_B_inv)

    # optimum error
    λ_opt = f(M, solution)

    # common parameters
    print_every = 500
    debug = verbose ? [:Iteration, (:Cost, " F(x): %1.11f | "), (:β, " β: %1.11f | "), print_every, (:Stepsize, " Stepsize: %1.11f | "), "\n", :Messages, :Stop] : []
    stopping_criterion = StopAfterIteration(max_iter)

    # naCG
    low_rank_parametrization_transform! = LowRankParametrizationTransform(sqrt_B_inv)
    retraction_method = ProjectionRetraction()
    vector_transport_method = NaturalProjectionTransport(low_rank_parametrization_transform!, λ_reg)
    restart_condition = RestartOnNonDescent()
    gradient_transform_method = NaturalGradientTransform(low_rank_parametrization_transform!, λ_reg)
    coefficient = Dict(
        "FR" => NaturalFletcherReevesCoefficient(),
        "PRP" => NaturalPolakRibiereCoefficient(low_rank_parametrization_transform!)
    )[coefficient_name]

    stepsize = Manopt.ArmijoLinesearchStepsize(M;
        retraction_method=retraction_method,
        contraction_factor=contraction_factor,
        sufficient_decrease=sufficient_decrease,
        stop_increasing_at_step=0,
        stop_decreasing_at_step=stop_decreasing_at_step,
        initial_guess=initial_guess
    )

    verbose && println("NCG:")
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
        record=[:Cost, AngleToSolution(solution) => :Angle,
            NormResidual(A, sqrt_B_inv, solution) => :NormResidual,
            DistanceToSolution(solution) => :Distance,
            RQError(λ_opt) => :RQError,
            :Iteration],
        evaluation=InplaceEvaluation(),
        return_state=true
    )
    values_ncg = get_record_action(result, :Iteration)

    # quasi-natural conjugate gradient on LowRankParameters: use only natural gradient, not transport and coefficient
    low_rank_parametrization_transform! = LowRankParametrizationTransform(sqrt_B_inv)
    retraction_method = ProjectionRetraction()
    vector_transport_method = ProjectionTransport()
    restart_condition = RestartOnNonDescent()
    gradient_transform_method = NaturalGradientTransform(low_rank_parametrization_transform!, λ_reg)
    coefficient = Dict(
        "PRP" => PolakRibiereCoefficient(vector_transport_method=vector_transport_method),
        "FR" => FletcherReevesCoefficient()
    )[coefficient_name]

    stepsize = Manopt.ArmijoLinesearchStepsize(M;
        retraction_method=retraction_method,
        contraction_factor=contraction_factor,
        sufficient_decrease=sufficient_decrease,
        stop_increasing_at_step=0,
        stop_decreasing_at_step=stop_decreasing_at_step,
        initial_guess=initial_guess
    )

    verbose && println("CNG:")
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
        record=[:Cost, AngleToSolution(solution) => :Angle,
            NormResidual(A, sqrt_B_inv, solution) => :NormResidual,
            DistanceToSolution(solution) => :Distance,
            RQError(λ_opt) => :RQError,
            :Iteration],
        evaluation=InplaceEvaluation(),
        return_state=true
    )
    values_qncg = get_record_action(result, :Iteration)

    # Natural Gradient
    low_rank_parametrization_transform! = LowRankParametrizationTransform(sqrt_B_inv)
    retraction_method = ProjectionRetraction()
    vector_transport_method = ProjectionTransport()
    restart_condition = NeverRestart()
    gradient_transform_method = NaturalGradientTransform(low_rank_parametrization_transform!, λ_reg)
    coefficient = SteepestDescentCoefficient()

    stepsize = Manopt.ArmijoLinesearchStepsize(M;
        retraction_method=retraction_method,
        contraction_factor=contraction_factor,
        sufficient_decrease=sufficient_decrease,
        stop_increasing_at_step=0,
        stop_decreasing_at_step=stop_decreasing_at_step,
        initial_guess=initial_guess
    )

    verbose && println("Natural Gradient:")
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
        record=[:Cost, AngleToSolution(solution) => :Angle,
            NormResidual(A, sqrt_B_inv, solution) => :NormResidual,
            DistanceToSolution(solution) => :Distance,
            RQError(λ_opt) => :RQError,
            :Iteration],
        evaluation=InplaceEvaluation(),
        return_state=true
    )
    values_ngd = get_record_action(result, :Iteration)

    # Conjugate  Gradient on LowRankParameters
    retraction_method = ProjectionRetraction()
    vector_transport_method = ProjectionTransport()
    restart_condition = RestartOnNonDescent()
    gradient_transform_method = IdentityGradientTransform()
    coefficient = Dict(
        "PRP" => PolakRibiereCoefficient(vector_transport_method=vector_transport_method),
        "FR" => FletcherReevesCoefficient()
    )[coefficient_name]

    stepsize = Manopt.ArmijoLinesearchStepsize(M;
        retraction_method=retraction_method,
        contraction_factor=contraction_factor,
        sufficient_decrease=sufficient_decrease,
        stop_increasing_at_step=0,
        stop_decreasing_at_step=stop_decreasing_at_step,
        initial_guess=initial_guess
    )

    verbose && println("RCG:")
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
        record=[:Cost, AngleToSolution(solution) => :Angle,
            NormResidual(A, sqrt_B_inv, solution) => :NormResidual,
            DistanceToSolution(solution) => :Distance,
            RQError(λ_opt) => :RQError,
            :Iteration],
        evaluation=InplaceEvaluation(),
        return_state=true
    )
    values_rcg = get_record_action(result, :Iteration)

    result = Dict(
        "naCG" => values_ncg,
        "QnaCG" => values_qncg,
        "naGD" => values_ngd,
        "RCG" => values_rcg
    )
    return result
end

function run_randomized_experiment(key, num_runs, coefficient_name, verbose)
    max_iter = 4000
    n = 100

    results = Dict()

    for i in 1:num_runs
        verbose && println("\n\nTest run #$(i)")

        # ill-conditioned ellipse
        κB = 1e2
        κA = 1e2
        V = Matrix(qr(randn(key, n, n)).Q)

        q_A = κA^(1/(n-1))
        D = q_A.^(range(1, n) .- n)
        A = V * Diagonal(D) * V'
        
        q_B = (sqrt(κB))^(1/(n - 4))
        D = [q_B.^(range(1, n - 3) .- 1)..., (ones(3) ./ sqrt(κB))...]
        sqrt_B_inv = V * Diagonal(1 ./ sqrt.(D)) * V'
        B = V * Diagonal(D) * V'

        @assert sqrt_B_inv * sqrt_B_inv ≈ inv(B)

        C = Symmetric(sqrt_B_inv' * A * sqrt_B_inv)
        i = argmin(eigvals(C, sortby=nothing))
        sol = V[:, i]
        @assert sol ≈ V[:, 1]
        println("Condition A: $(cond(A))")
        @assert cond(A) ≈ κA
        println("Condition B: $(cond(B))")
        @assert cond(B) ≈ κB
        println("Condition C: $(cond(C))")

        # initial points
        p0 = randn(key, n)
        p0 ./= norm(p0)

        result = run_experiment(
            n, A, sqrt_B_inv, p0,
            sol,
            coefficient_name,
            max_iter,
            verbose,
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

function create_result_plot(results, type=:Cost)
    markevery=250
    ylabel = Dict(
        :Angle => "Angle to solution",
        :Distance => "relative distance to θ*",
        :Cost => "Rayleigh Quotient",
        :NormResidual => "Norm of Residual",
        :RQError => "distance to optimal eigenvalue"
    )[type]
    yscale = Dict(
        :Angle => :log10,
        :Distance => :log10,
        :RQError => :log10,
        :Cost => :identity,
        :NormResidual => :log10
    )[type]
    p = plot(
        yscale=yscale,
        yticks=(10.0 .^ (0:-2:-16)),
        ylims=(1e-18, 1),
        xlabel="iteration",
        minorgrid=true,
        ylabel=ylabel,
        legend=:right)

    methods = collect(keys(results))

    # Extract test error and time
    errors = Dict(method => [record[type] for record in results[method]] for method in methods)

    for (i, method) in enumerate(methods)
        runs = errors[method]
        maxlen = maximum(length.(runs))

        # Pad each run with last value if necessary
        padded = [vcat(r, fill(last(r), maxlen - length(r))) for r in runs]
        R = reduce(hcat, padded)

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
    num_runs = 100
    coefficient_names = ["FR", "PRP"]
    verbose = true
    reuse_existing = false
    plot_quantity = :RQError

    for coefficient_name in coefficient_names
        result_name = "rayleigh_quotient_$(num_runs)_$(coefficient_name)"
        results_filename = "results/$(result_name).jld2"

        if reuse_existing && isfile(results_filename)
            @load results_filename results
        else
            results = run_randomized_experiment(key, num_runs, coefficient_name, verbose)
            @save results_filename results
        end

        p = create_result_plot(results, plot_quantity)
        savefig(p, "results/$(result_name)_$(string(plot_quantity)).pdf")
        display(p)
    end
end
##
main()