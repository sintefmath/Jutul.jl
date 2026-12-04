struct DiagonalPrecondFactorization{V}
    D::V
    minbatch::Int64
end

function update_preconditioner!(jac::DiagonalPreconditioner, A, b, context, executor)
    mb = minbatch(A)
    if isnothing(jac.factor)
        n = size(A, 1)
        D = Vector{eltype(A)}(undef, n)
        @inbounds for i in 1:n
            D[i] = A[i, i]
        end
        jac.factor = DiagonalPrecondFactorization(D, mb)
        d = length(b[1])
        jac.dim = d .* size(A)
    end
    D = jac.factor
    jac.minbatch = mb
    return diagonal_precond!(D, A, jac)
end

function diagonal_precond!(Diag, A, jac)
    D = Diag.D
    mb = minbatch(A)
    return batch_for(eachindex(D); minbatch = mb) do i
        @inbounds D[i] = diagonal_precond(A, i, jac)
    end
end

function apply!(x, jac::DiagonalPreconditioner, y, arg...)
    D = jac.factor.D

    s = D[1]
    N = size(s, 1)
    T = eltype(s)
    Vt = SVector{N, T}
    as_svec = (x) -> reinterpret(Vt, x)

    # Solve by reinterpreting vectors to block (=SVector) vectors
    return diag_parmul!(as_svec(x), D, as_svec(y), minbatch(jac))
end

function operator_nrows(jac::DiagonalPreconditioner)
    return jac.dim[1]
end

function diag_parmul!(x, D, y, mb)
    return batch_for(eachindex(x, y, D); minbatch = mb) do i
        @inbounds x[i] = D[i] * y[i]
    end
end

function ldiv!(x, Diag::DiagonalPrecondFactorization, y)
    mb = Diag.minbatch
    D = Diag.D
    return batch_for(eachindex(x, y, D); minbatch = mb) do i
        @inbounds x[i] = D[i] * y[i]
    end
end
