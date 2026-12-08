import Base.getindex

function Base.getindex(ls::MultiLinearizedSystem, i, j = i)
    return ls.subsystems[i, j]
end

function Base.getindex(ls::LinearizedSystem, i, j = i)
    @assert i == j == 1
    return ls
end

number_of_subsystems(ls::LinearizedSystem) = 1
number_of_subsystems(ls::MultiLinearizedSystem) = size(ls.subsystems, 1)

do_schur(sys) = sys.reduction == :schur_apply

function prepare_linear_solve!(sys::MultiLinearizedSystem; update = true)
    return if do_schur(sys)
        _, C, _, E, a, b = get_schur_blocks!(sys, true, update = update)
        # The following is the in-place version of a -= C*(E\b)
        n = length(E)
        batch_for(1:n) do i
            b_buf, = sys.schur_buffer[i + 1]
            ldiv!(b_buf, E[i], b[i])
        end
        for i in 1:n
            b_buf, = sys.schur_buffer[i + 1]
            mul!(a, C[i], b_buf, -1.0, 1.0)
        end
    end
end


function get_schur_blocks!(
        sys, include_r = true;
        update = false,
        keep_ix = 1,
        elim_ix = 2:size(sys.subsystems, 1),
        factorized = true
    )
    keep = sys[keep_ix, keep_ix]
    elim = map(i -> sys[i, i], elim_ix)

    B = keep.jac
    C = map(i -> sys[keep_ix, i].jac, elim_ix)
    D = map(i -> sys[i, keep_ix].jac, elim_ix)
    E = map(x -> x.jac, elim)

    F = sys.factor

    if update
        E_lu = update_preconditioner!(F, lu, lu!, E, default_executor())
    else
        E_lu = F.factor
    end
    ϵ = factorized ? E_lu : E
    if include_r
        a = vector_residual(keep)
        b = vector_residual(elim)
        return (B, C, D, ϵ, a, b)
    else
        return (B, C, D, ϵ)
    end
end

function vector_residual(sys::MultiLinearizedSystem)
    if do_schur(sys)
        r = vector_residual(sys[1, 1])
    else
        r = sys.r
    end
    return r
end

function linear_operator(sys::MultiLinearizedSystem; skip_red = false)
    if do_schur(sys) && !skip_red
        B, C, D, E = get_schur_blocks!(sys, false)
        # A = B - CE\D
        n = size(first(C), 1)
        residual_type = eltype(sys[1, 1].r)
        scalar_type = eltype(sys.r_buffer)
        apply! = get_schur_apply(
            sys.schur_buffer, Val(residual_type), B, C, D, E
        )
        op = LinearOperator(scalar_type, n, n, false, false, apply!)
    else
        S = sys.subsystems
        if true
            @assert size(S) == (2, 2) "Only supported for 2x2 blocks"
            ops = map(linear_operator, S)
            op = vcat(hcat(ops[1, 1], ops[1, 2]), hcat(ops[2, 1], ops[2, 2]))
        else
            d = size(S, 2)
            ops = map(linear_operator, vec(S))
            op = hvcat(size(S), ops...)
        end
    end
    return op
end

function get_schur_apply(schur_buffers, Tv, B, C, D, E)
    return (res, x, α, β) -> schur_mul!(res, schur_buffers, Tv, B, C, D, E, x, α, β)
end

function update_dx_from_vector!(sys::MultiLinearizedSystem, dx_from_solver; dx = sys.dx)
    return if do_schur(sys)
        Δx = dx_from_solver
        _, C, D, E, _, b = get_schur_blocks!(sys)
        n = length(dx_from_solver)
        m = length(dx)

        x = view(dx, 1:n)
        y = view(dx, (n + 1):m)

        schur_dx_update!(x, y, C, D, E, b, sys, dx_from_solver, Δx, sys.schur_buffer)
    else
        @. dx = -dx_from_solver
    end
end

function schur_dx_update!(x, y, C, D, E, b, sys, dx, Δx, buffers)
    @. x = -dx
    # We want to do (in-place):
    # dy = B = -E\(b - D*Δx) = E\(D*Δx - b)
    offset = 0
    n = length(D)
    return @inbounds for i in 1:n
        b_i = b[i]
        n = length(b_i)
        buf_b, = buffers[i + 1]
        mul!(buf_b, D[i], Δx)
        # now buf_b = D*Δx
        buf_b .-= b_i
        y_i = view(y, (offset + 1):(offset + n))
        ldiv!(y_i, E[i], buf_b)
        offset += length(b_i)
    end
end

@inline function schur_mul_internal!(
        res, res_v, schur_buffers, B, C, D, E, x, x_v, α, β::T
    ) where {T}
    backend = KAPreconditioners.KernelAbstractions.get_backend(x)
    host_execution = backend isa KAPreconditioners.KernelAbstractions.CPU
    @tic "spmv (schur)" begin
        n = length(D)
        if host_execution
            batch_for(1:n) do i
                @inbounds b_buf_1, b_buf_2 = schur_buffers[i + 1]
                @inbounds D_i = D[i]
                @inbounds E_i = E[i]
                mul!(b_buf_2, D_i, x)
                ldiv!(b_buf_1, E_i, b_buf_2)
            end
            # Distinct eliminated blocks can contribute to the same residual row.
            @inbounds for i in 1:n
                b_buf_1, _ = schur_buffers[i + 1]
                C_i = C[i]
                mul!(res, C_i, b_buf_1, -α, true)
            end
        else
            for i in 1:n
                @inbounds b_buf_1, b_buf_2 = schur_buffers[i + 1]
                @inbounds D_i = D[i]
                @inbounds E_i = E[i]
                @inbounds C_i = C[i]
                mul!(b_buf_2, D_i, x)
                ldiv!(b_buf_1, E_i, b_buf_2)
                mul!(res, C_i, b_buf_1, -α, true)
            end
        end
    end
    return res
end

@inline function schur_mul!(res, schur_buffers, ::Val{r_type}, B, C, D, E, x, α, β) where {r_type}
    # This function does:
    # res ← β*res + α*(B*x - C*(E\(D*x)))
    n = size(B, 2)
    res_v = unsafe_reinterpret(r_type, res, n)
    x_v = unsafe_reinterpret(r_type, x, n)
    @tic "spmv (block)" mul!(res_v, B, x_v, α, β)
    return schur_mul_internal!(res, res_v, schur_buffers, B, C, D, E, x, x_v, α, true)
end

function jacobian(sys::MultiLinearizedSystem)
    if do_schur(sys)
        J = sys[1, 1].jac
    else
        error("Jacobian for multi-system without Schur reduction is not supported.")
    end
    return J
end

function residual(sys::MultiLinearizedSystem)
    if do_schur(sys)
        r = sys[1, 1].r
    else
        error("Residual for multi-system without Schur reduction is not supported.")
    end
    return r
end

function linear_system_context(model, sys::MultiLinearizedSystem)
    if do_schur(sys)
        ctx = first(model.models).context
    else
        error("Context for multi-system without Schur reduction is not supported (may not be unique).")
    end
    return ctx
end

function apply_scaling_to_linearized_system!(lsys::MultiLinearizedSystem, F, type::Symbol, dt)
    if type != :none
        n = number_of_subsystems(lsys)
        if isnothing(F)
            F = Vector{Any}(undef, n)
            F .= nothing
        end
        for i in 1:n
            diag_sys = lsys[i, i]
            diag_sys, F[i] = apply_scaling_to_linearized_system!(diag_sys, F[i], type, dt)
        end

        for i in 1:n
            for j in 1:n
                if i == j
                    continue
                end
                block = lsys[i, j]
                F_ij = F[i]
                apply_scaling_to_linearized_system!(block, F_ij, type, dt)
            end
        end
    end
    return (lsys, F)
end
