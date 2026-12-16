function representation_size(M::ProductManifold)
    s = 0
    for Mi in M.manifolds
        s += prod(Manifolds.get_parameter(Mi.size))
    end
    return s
end

function to_vector(::ProductManifold, X)
    return deepcopy(X)
end

function to_vector!(::ProductManifold, v, X)
    return copyto!(v, X)
end

function from_vector!(M::ProductManifold, Y, v)
    return copyto!(Y, v)
end