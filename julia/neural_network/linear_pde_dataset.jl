

function solution(x, μ=0.2)
     return - exp(x/μ) / (exp(1/μ) - 1) + x + 1 / (exp(1/μ) - 1)
end


function create_linear_pde_dataset(num_samples)
    inputs = collect(range(0, 1, num_samples))
    inputs = reshape(inputs, :, num_samples)
    targets = zeros(size(inputs))
    return inputs, targets
end