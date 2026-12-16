import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import flatten_util

@jax.jit
def nn_forward(inputs, params):
    return jax.vmap(nn_forward_single, in_axes=(1, None))(inputs, params).T

@jax.jit
def nn_forward_single(input, params):
    x = input
    W1, b1, W2, b2, W3, b3 = params
    x = jnp.einsum('ij,j->i', W1, x)
    x = jnp.tanh(x + b1)
    x = jnp.einsum('ij,j->i', W2, x)
    x = jnp.tanh(x + b2)
    x = jnp.einsum('ij,j->i', W3, x) + b3
    x = x * input * (1.0 - input)
    return x

@jax.jit
def dx(inputs, params):
    res = jax.vmap(jax.jacfwd(nn_forward_single, argnums=0), in_axes=(1, None))(inputs, params)
    return res[:, 1, :].T

@jax.jit
def dxx(inputs, params):
    res = jax.vmap(jax.jacfwd(jax.jacrev(nn_forward_single, argnums=0), argnums=0), in_axes=(1, None))(inputs, params)
    return res[:, 1, 1, :].T

@jax.jit
def model_forward(inputs, params, μ=0.2):
   return dx(inputs, params) - μ * dxx(inputs, params) - 1

@jax.jit
def loss(inputs, targets, params):
    inputs = jnp.asarray(inputs)
    targets = jnp.asarray(targets)
    params = tuple(jnp.asarray(x) for x in params)
    return 0.5 * jnp.mean((model_forward(inputs, params) - targets)**2)

@jax.jit
def grad(inputs, targets, params):
    inputs = jnp.asarray(inputs)
    targets = jnp.asarray(targets)
    params = tuple(jnp.asarray(x) for x in params)
    g = jax.jacfwd(loss, argnums=2)(inputs, targets, params)
    return g

@jax.jit
def param_transform_residual(inputs, p1, p2, X):
    inputs = jnp.asarray(inputs)
    p1 = tuple(jnp.asarray(x) for x in p1)
    p2 = tuple(jnp.asarray(x) for x in p2)
    X = tuple(jnp.asarray(x) for x in X)

    def f(x):
        return model_forward(inputs, x)
    # pushforward X at p2
    _, v = jax.jvp(f, (p2, ), (X, ))

    # manual pullback v at p1
    flat_p1, unravel = flatten_util.ravel_pytree(p1)
    def f_flat(p):
        return model_forward(inputs, unravel(p))
    J = jax.jacfwd(f_flat)(flat_p1)
    Y = unravel(J.T[:, :, 1] @ v[1, :])

    # for some reason vjp does not work
    # _, vjp_fun = jax.vjp(f, p1)
    # Y = vjp_fun(v)[0]

    Y = jax.tree.map(lambda x: x / inputs.shape[1], Y)
    return Y


@jax.jit
def param_transform_functional(inputs, p1, p2, X):
    inputs = jnp.asarray(inputs)
    p1 = tuple(jnp.asarray(x) for x in p1)
    p2 = tuple(jnp.asarray(x) for x in p2)
    X = tuple(jnp.asarray(x) for x in X)

    def f(x):
        return nn_forward(inputs, x)
    # pushforward X at p2
    _, v = jax.jvp(f, (p2, ), (X, ))

    # manual pullback v at p1
    flat_p1, unravel = flatten_util.ravel_pytree(p1)
    def f_flat(p):
        return nn_forward(inputs, unravel(p))
    J = jax.jacfwd(f_flat)(flat_p1)
    Y = unravel(J.T[:, :, 1] @ v[1, :])

    # for some reason vjp does not work
    # _, vjp_fun = jax.vjp(f, p1)
    # Y = vjp_fun(v)[0]

    Y = jax.tree.map(lambda x: x / inputs.shape[1], Y)
    return Y

@jax.jit
def natural_gradient_residual_SVD_solve(inputs, p, λ=0.):
    inputs = jnp.asarray(inputs)
    params = tuple(jnp.asarray(x) for x in p)

    flat_params, unravel = flatten_util.ravel_pytree(params)
    def f_flat(x):
            return model_forward(inputs, unravel(x))
    jacobian = jax.jacfwd(f_flat)(flat_params).squeeze() # num_params x num_inputs

    # we omit the factor 1/m both on the lhs and the rhs
    # the gradient is the evaluated model because the loss is the least-squares loss
    r_grad = model_forward(inputs, params).squeeze()

    U, S, Vt = jnp.linalg.svd(jacobian, full_matrices=False)

    # spectral flooring
    eps = λ * S[0]
    mask = S >= jnp.array(eps)
    S_geq = jnp.where(mask, S, 1)
    S_inv = jnp.where(mask, 1 / S_geq, eps)

    flat_n_grad = Vt.T @ jnp.diag(S_inv) @ U.T @ r_grad
    params = unravel(flat_n_grad)
    return params

@jax.jit
def natural_transport_residual_SVD_solve(inputs, p_old, p, X, λ=0.):
    inputs = jnp.asarray(inputs)
    params_old = tuple(jnp.asarray(x) for x in p_old)
    params = tuple(jnp.asarray(x) for x in p)
    params_X = tuple(jnp.asarray(x) for x in X)

    flat_params, unravel = flatten_util.ravel_pytree(params)
    flat_params_old, _ = flatten_util.ravel_pytree(params_old)
    flat_params_X, _ = flatten_util.ravel_pytree(params_X)

    def f_flat(x):
            return model_forward(inputs, unravel(x))
    
    rhs = jax.jacfwd(f_flat, argnums=1)(flat_params_old).squeeze().T @ flat_params_X

    jacobian = jax.jacfwd(f_flat)(flat_params).squeeze() # num_params x num_inputs
    U, S, Vt = jnp.linalg.svd(jacobian, full_matrices=False)

    eps = λ * S[0]
    mask = S >= jnp.array(eps)
    S_geq = jnp.where(mask, S, 1)
    S_inv = jnp.where(mask, 1 / S_geq, eps)

    flat_n_grad = Vt.T @ jnp.diag(S_inv) @ U.T @ rhs
    params = unravel(flat_n_grad)
    return params

@jax.jit
def natural_gradient_functional_SVD_solve(inputs, p, λ=0.):
    inputs = jnp.asarray(inputs)
    params = tuple(jnp.asarray(x) for x in p)

    flat_params, unravel = flatten_util.ravel_pytree(params)
    def f_flat(x):
            return nn_forward(inputs, unravel(x))
    jacobian = jax.jacfwd(f_flat)(flat_params).squeeze() # num_params x num_inputs

    # we omit the factor 1/m both on the lhs and the rhs
    r_grad = nn_forward(inputs, params).squeeze()

    U, S, Vt = jnp.linalg.svd(jacobian, full_matrices=False)

    # spectral flooring
    eps = λ * S[0]
    mask = S >= jnp.array(eps)
    S_geq = jnp.where(mask, S, 1)
    S_inv = jnp.where(mask, 1 / S_geq, eps)

    flat_n_grad = Vt.T @ jnp.diag(S_inv) @ U.T @ r_grad
    params = unravel(flat_n_grad)
    return params

@jax.jit
def natural_transport_functional_SVD_solve(inputs, p_old, p, X, λ=0.):
    inputs = jnp.asarray(inputs)
    params_old = tuple(jnp.asarray(x) for x in p_old)
    params = tuple(jnp.asarray(x) for x in p)
    params_X = tuple(jnp.asarray(x) for x in X)

    flat_params, unravel = flatten_util.ravel_pytree(params)
    flat_params_old, _ = flatten_util.ravel_pytree(params_old)
    flat_params_X, _ = flatten_util.ravel_pytree(params_X)

    def f_flat(x):
            return model_forward(inputs, unravel(x))
    
    rhs = jax.jacfwd(f_flat, argnums=1)(flat_params_old).squeeze().T @ flat_params_X

    jacobian = jax.jacfwd(f_flat)(flat_params).squeeze() # num_params x num_inputs
    U, S, Vt = jnp.linalg.svd(jacobian, full_matrices=False)

    eps = λ * S[0]
    mask = S >= jnp.array(eps)
    S_geq = jnp.where(mask, S, 1)
    S_inv = jnp.where(mask, 1 / S_geq, eps)

    flat_n_grad = Vt.T @ jnp.diag(S_inv) @ U.T @ rhs
    params = unravel(flat_n_grad)
    return params

@jax.jit
def natural_gradient_singular_values(inputs, p):
    inputs = jnp.asarray(inputs)
    params = tuple(jnp.asarray(x) for x in p)

    flat_params, unravel = flatten_util.ravel_pytree(params)
    def f_flat(x):
            return model_forward(inputs, unravel(x))
    jacobian = jax.jacfwd(f_flat)(flat_params).squeeze() # num_params x num_inputs

    return jnp.linalg.svdvals(jacobian)