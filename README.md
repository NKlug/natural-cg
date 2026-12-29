## Natural Riemannian Non-Linear Conjugate Gradient Method

This repository contains the code for the numerical experiments of the paper

_Natural Riemannian Non-Linear Conjugate Gradient Method_.
N. Klug, H. Sato, A. Uschmajew. [arXiv 2612.45234](https://arxiv.org/abs/2612.45234), 2026.

The experiments are implemented in Julia, mainly using the libraries [Manifolds.jl](https://github.com/JuliaManifolds/Manifolds.jl) and [Manopt.jl](https://github.com/JuliaManifolds/Manopt.jl). In particular, the code is based on the Manopt.jl implementation of the Riemannian [non-linear CG](https://manoptjl.org/stable/solvers/conjugate_gradient_descent/) algorithm.

Note that the code is not fully optimized and is not always suitable for runtime comparisons.

### Using the naCG algorithm
The proposed naCG algorithm is implemented using the Manopt.jl API. It can be used similar to the Riemannian [non-linear CG](https://manoptjl.org/stable/solvers/conjugate_gradient_descent/) algorithm provided in [Manopt.jl](https://github.com/JuliaManifolds/Manopt.jl). Using it can, e.g., look like the following:

```julia
    M = # manifold of feasible points
    f = # target function
    grad_f = # Riemannian gradient of the target function
    p0 = # initial point 

    parametrization_transform! = # problem-dependent implementation of the map Dτ(θ)*Dτ(θ)    
    vector_transport_method = NaturalProjectionTransport(low_rank_parametrization_transform!)    
    gradient_transform_method = NaturalGradientTransform(low_rank_parametrization_transform!)
    coefficient = NaturalPolakRibiereCoefficient(low_rank_parametrization_transform!)
    retraction_method = ProjectionRetraction()        
    restart_condition = RestartOnNonDescent()

    stopping_criterion = StopAfterIteration(100)
    stepsize = Manopt.ArmijoLinesearchStepsize(M; [...])

    result = custom_conjugate_gradient_descent(
        M, f,grad_f, p0,
        retraction_method=retraction_method,
        coefficient=coefficient,
        vector_transport_method=vector_transport_method,
        gradient_transform_method=gradient_transform_method,
        restart_condition=restart_condition,
        stopping_criterion=stopping_criterion,
        stepsize=stepsize,
        evaluation=InplaceEvaluation()
    )
```
This implementation uses the linear CG method to solve the natural gradient and natural projection transport linear systems. Let `τ(θ)` denote the parametrization and `Dτ(θ)` its derivative. Solving the systems with the linear CG method requires a function `parametrization_transform!(M, Y, p1, p2, X)` which takes the manifold `M`, a tangent vector `X`, manifold points `p1, p2` and stores the result of `Dτ(p1)*Dτ(p2)[X]` in `Y`. This function is used internally by `NaturalProjectionTransport` and `NaturalGradientTransform` to solve the linear systems. 

Note that this is not always the fastest, but instead a very general way to solve the linear systems. Solvers taylored to specific applications might be significantly faster.

### Running the experiments

To install the dependencies, run the following command from the base directory.
```bash
julia --project=julia/env -e 'using Pkg; Pkg.instantiate(); using CondaPkg; CondaPkg.resolve()'
```

The scripts to run the experiments are located in the folder `julia/experiments`. These are exactly the scripts that were used to generate the plots depicted in the publication. The scripts can be executed by running e.g. 
```bash
julia --project=julia/env julia/experiments/generalized_rayleigh_quotient.jl
```
The PINN experiments use a Python jax backend and can be run e.g. with
```bash
JULIA_PYTHONCALL_EXE=julia/env/.CondaPkg/.pixi/envs/default/bin/python3
julia --project=julia/env julia/experiments/linear_pde_mlp.jl
```
The resulting plots are then stored in the `results/` directory. It currently contains the plots depicted in the paper.

In order to run the tensor completion experiment for the hyperspectral dataset, you first need to download the "Ribeira" hyperspectral image and store it in the `data/` folder in the base directory. It can be downloaded e.g. from [here](https://sites.google.com/view/sergionascimento/home/scientific-data/hyperspectral-images-of-natural-scenes-2004).

