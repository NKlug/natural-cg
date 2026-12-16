function ManifoldsBase.retract_polar!(
        ::Tucker, q::TuckerPoint, p::TuckerPoint{T, D}, x::TuckerTangentVector,
    ) where {T, D}
    U = p.hosvd.U
    V = x.U̇
    ℭ = p.hosvd.core
    𝔊 = x.Ċ
    r⃗ = size(ℭ)

    # Build the core tensor S and the factors [Uᵈ  Vᵈ]
    S = zeros(T, 2 .* size(ℭ))
    S[CartesianIndices(ℭ)] = ℭ + 𝔊
    UQ = Matrix{T}[]
    buffer = similar(ℭ)
    for k in 1:D
        # We make the following adaptation to Kressner2014:
        # Fix the i'th term of the sum and replace Vᵢ by Qᵢ Rᵢ.
        # We can absorb the R factor into the core by replacing Vᵢ by Qᵢ
        # and C (in the i'th term of the sum) by C ×ᵢ Rᵢ
        Q, R = qr(V[k])
        idxOffset = CartesianIndex(ntuple(i -> i == k ? r⃗[k] : 0, D))
        ℭ⨉ₖR = Manifolds.tensor_fold!(buffer, R * Manifolds.tensor_unfold!(buffer, ℭ, k), k)
        S[CartesianIndices(ℭ) .+ idxOffset] = ℭ⨉ₖR
        push!(UQ, hcat(U[k], Matrix(Q)))
    end

    #Convert to truncated HOSVD of p + x
    # hosvd_S = Manifolds.st_hosvd(S, r⃗)
    hosvd_S = hosvd(S, r⃗)
    factors = UQ .* hosvd_S.U
    for i in 1:D
        q.hosvd.U[i] .= factors[i]
        q.hosvd.σ[i] .= hosvd_S.σ[i]
    end
    q.hosvd.core .= hosvd_S.core
    return q
end

function hosvd(𝔄, mlrank = size(𝔄))
    # regular hosvd
    T = eltype(𝔄)
    D = ndims(𝔄)
    A = 𝔄

    r1, r2, r3 = mlrank
    n1, n2, n3 = size(A)
    A1 = reshape(A, n1, n2 * n3)
    A2 = reshape(permutedims(A, (2, 1, 3)), n2, n1 * n3)
    A3 = reshape(A, n1 * n2, n3)'

    U1, S1, _ = svd(A1)
    U1 = U1[:, 1:r1]
    S1 = S1[1:r1]
    U2, S2, _ = svd(A2)
    U2 = U2[:, 1:r2]
    S2 = S2[1:r2]
    U3, S3, _ = svd(A3)
    U3 = U3[:, 1:r3]
    S3 = S3[1:r3]

    @tullio core[i1, i2, i3] := A[j1, j2, j3] * U1[j1, i1] * U2[j2, i2] * U3[j3, i3]
    U = ntuple(i -> [U1, U2, U3][i], 3)
    S = ntuple(i -> [S1, S2, S3][i], 3)
    return Manifolds.HOSVD{T, D}(U, core, S)
end