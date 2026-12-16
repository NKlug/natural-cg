function solution(x)
     return cos(π * x)
end


function create_non_linear_pde_dataset(num_samples)
    inputs = collect(range(-1, 1, num_samples))
    inputs = reshape(inputs, :, num_samples)
    targets = zeros(size(inputs))
    return inputs, targets
end