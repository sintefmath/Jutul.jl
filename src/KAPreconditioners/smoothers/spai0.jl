@inline spai0_scale(value::Number, damping) = abs2(value)
@inline spai0_scale(value, damping) = zero(damping)

@inline function spai0_inverse(diagonal::Number, scale, damping)
    return if iszero(scale)
        zero(diagonal)
    else
        damping * diagonal / scale
    end
end

@inline spai0_inverse(diagonal, scale, damping) = damping * inv(diagonal)

@inline function spai0_row_inverse(diagonal::Number, scale::AbstractFloat, damping, rp, values, row)
    if isfinite(scale) && scale >= floatmin(typeof(scale))
        return spai0_inverse(diagonal, scale, damping)
    end
    # Recover from overflow or underflow in the squared row norm without
    # changing the fast path for ordinarily scaled matrices.
    magnitude = zero(real(diagonal))
    @inbounds for k in rp[row]:(rp[row + 1] - 1)
        magnitude = max(magnitude, abs(values[k]))
    end
    iszero(magnitude) && return zero(diagonal)
    normalized_scale = zero(damping)
    @inbounds for k in rp[row]:(rp[row + 1] - 1)
        normalized_scale += abs2(values[k] / magnitude)
    end
    return (damping * (diagonal / magnitude) / normalized_scale) / magnitude
end

@inline spai0_row_inverse(diagonal, scale, damping, rp, values, row) =
    spai0_inverse(diagonal, scale, damping)

@inline function l1_jacobi_inverse(diagonal, row_norm, damping, rp, values, row)
    iszero(row_norm) && return zero(diagonal)
    weight = diagonal < 0 ? -damping : damping
    isfinite(row_norm) && return weight / row_norm
    # The inverse row norm can be representable even if the norm overflowed.
    largest = zero(damping)
    @inbounds for k in rp[row]:(rp[row + 1] - 1)
        largest = max(largest, abs(values[k]))
    end
    scaled_norm = zero(damping)
    @inbounds for k in rp[row]:(rp[row + 1] - 1)
        scaled_norm += abs(values[k]) / largest
    end
    return (weight / scaled_norm) / largest
end

@inline function jacobi_row_inverse(rp, cv, values, row, damping, scaling)
    diagonal = zero(eltype(values))
    scale = zero(damping)
    use_l1 = eltype(values) <: AbstractFloat && scaling == L1JacobiScaling
    @inbounds for k in rp[row]:(rp[row + 1] - 1)
        value = values[k]
        cv[k] == row && (diagonal += value)
        scale += use_l1 ? abs(value) : spai0_scale(value, damping)
    end
    if eltype(values) <: AbstractFloat
        if use_l1
            return l1_jacobi_inverse(diagonal, scale, one(damping), rp, values, row)
        elseif scaling == SPAI0WithL1OnZeroDiagonal && iszero(diagonal)
            # PMIS can legitimately give this row an empty interpolation stencil.
            # SPAI0 alone would then leave this component fixed for every RHS.
            row_norm = zero(damping)
            @inbounds for k in rp[row]:(rp[row + 1] - 1)
                row_norm += abs(values[k])
            end
            return l1_jacobi_inverse(diagonal, row_norm, damping, rp, values, row)
        end
    end
    return spai0_row_inverse(diagonal, scale, damping, rp, values, row)
end

@kernel function spai0_setup_kernel!(d, @Const(rp), @Const(cv), @Const(av), damping, scaling, n)
    i = @index(Global)
    if i <= n
        @inbounds d[i] = jacobi_row_inverse(rp, cv, av, i, damping, scaling)
    end
end

@kernel function spai0_step_kernel!(
        dst, @Const(src), @Const(b), @Const(d),
        @Const(rp), @Const(cv), @Const(av), n
    )
    i = @index(Global)
    if i <= n
        residual = b[i]
        @inbounds for k in rp[i]:(rp[i + 1] - 1)
            residual -= av[k] * src[cv[k]]
        end
        @inbounds dst[i] = src[i] + d[i] * residual
    end
end

@kernel function spai0_apply_kernel!(x, @Const(b), @Const(d), n)
    i = @index(Global)
    if i <= n
        @inbounds x[i] = d[i] * b[i]
    end
end

@kernel function spai0_residual_step_kernel!(
        dst, @Const(src), @Const(residual),
        @Const(d), n
    )
    i = @index(Global)
    if i <= n
        @inbounds dst[i] = src[i] + d[i] * residual[i]
    end
end

@kernel function spai0_zero_residual_step_kernel!(
        dst, @Const(residual),
        @Const(d), n
    )
    i = @index(Global)
    if i <= n
        @inbounds dst[i] = d[i] * residual[i]
    end
end

@kernel function zero_spai0_residual_kernel!(
        x, residual, @Const(b), @Const(d),
        @Const(rp), @Const(cv),
        @Const(av), n
    )
    i = @index(Global)
    if i <= n
        ax = zero(eltype(residual))
        @inbounds for k in rp[i]:(rp[i + 1] - 1)
            j = cv[k]
            # Use the same correction that is stored in x.
            ax += av[k] * convert(eltype(x), d[j] * b[j])
        end
        @inbounds begin
            x[i] = d[i] * b[i]
            residual[i] = b[i] - ax
        end
    end
end

@kernel function spai0_subgroup_kernel!(
        x, residual, @Const(src), @Const(b), @Const(d),
        @Const(rp), @Const(cv), @Const(av), n::I,
        ::Val{Lanes}, ::Val{Stage}
    ) where {I, Lanes, Stage}
    index = (@index(Global, Linear)) % I - one(I)
    stride = I(Lanes)
    # Lanes is a power of two, so the low bits are the lane within the row.
    row = (index >>> trailing_zeros(Lanes)) + one(I)
    lane = index & (stride - one(I))
    product = zero(eltype(b))
    @inbounds if row <= n
        k = I(rp[row]) + lane
        stop = I(rp[row + one(I)])
        while k < stop
            col = cv[k]
            if Stage === :zero
                product = muladd(av[k], d[col] * b[col], product)
            else
                product = muladd(av[k], src[col], product)
            end
            k += stride
        end
    end
    # Including the padded rows keeps every lane active for the shuffles.
    offset = Lanes ÷ 2
    while offset > 0
        product += KernelAbstractions.KI.shfl_xor(product, offset)
        offset >>= 1
    end
    @inbounds if iszero(lane) && row <= n
        r = b[row] - product
        if Stage === :zero
            x[row] = d[row] * b[row]
            residual[row] = r
        elseif Stage === :residual
            residual[row] = r
        else
            x[row] = src[row] + d[row] * r
        end
    end
end

spai0_sweep(A) = nothing

function spai0_sweep(A::StaticSparsityMatrixCSR{T}) where {T <: Union{Float32, Float64}}
    backend = matrix_backend(A)
    backend isa KernelAbstractions.CPU && return nothing
    KI = KernelAbstractions.KI
    KI.supports_linear_subgroups(backend) && KI.supports_shuffle(backend, T) || return nothing
    subgroup_size = KI.sub_group_size(backend)
    subgroup_size > 1 && ispow2(subgroup_size) || return nothing
    workgroup_limit = min(
        128, matrix_kernel_block_size(A),
        KI.max_work_group_size(backend), first(KI.max_work_group_dims(backend))
    )
    n, entries = matrix_nrows(A), matrix_nonzeros(A)
    (n > 0 && workgroup_limit > 0) || return nothing
    # The SPE10 pressure hierarchy favors fewer lanes per row on large levels
    # with plenty of rows in flight. Short rows avoid the shuffle altogether.
    split_zero = entries >= 1_000_000
    lanes = if entries <= 512 || cld(entries, n) <= 9
        1
    elseif entries >= 3_000_000
        4
    elseif split_zero
        8
    elseif entries >= 20_000
        16
    else
        8
    end
    lanes = min(lanes, subgroup_size, prevpow(2, workgroup_limit))
    workgroup = if lanes == 1
        min(subgroup_size, workgroup_limit)
    else
        workgroup_limit - rem(workgroup_limit, lanes)
    end
    groups = cld(n, workgroup ÷ lanes)
    groups <= min(first(KI.max_num_groups(backend)), typemax(Int) ÷ workgroup) || return nothing
    entries <= typemax(Int) - lanes || return nothing
    return SPAI0Sweep(lanes, workgroup, lanes > 1 && split_zero)
end

function spai0_subgroup_sweep!(x, residual, src, b, d, A, workgroup, ::Val{Lanes}, stage) where {Lanes}
    n = matrix_nrows(A)
    ndrange = cld(n, workgroup ÷ Lanes) * workgroup
    # Keep CSR arithmetic in the stored index type when it can also represent
    # the padded launch and the largest lane-strided pointer increment.
    I = eltype(A.rowptr)
    last_index = max(ndrange, matrix_nonzeros(A) + Lanes)
    kernel_n = last_index <= typemax(I) ? I(n) : n
    kernel! = spai0_subgroup_kernel!(matrix_backend(A), workgroup)
    kernel!(
        x, residual, src, b, d, A.rowptr, A.colval, A.nzval,
        kernel_n, Val(Lanes), stage; ndrange
    )
    return nothing
end

function setup_smoother(
        A::StaticSparsityMatrixCSR{Tv}, config::SPAI0 = SPAI0();
        reuse = nothing, reallocation_tracker = nothing, scaling = SPAI0Scaling
    ) where {Tv}
    require_square_matrix(A, "SPAI0")
    compatible = reuse isa SPAI0State && reuse.n == matrix_nrows(A) &&
        same_backend(reuse.backend, matrix_backend(A)) &&
        eltype(reuse.diagonal) === Tv
    if compatible
        reuse.config = config
        reuse.scaling = scaling
        return update_smoother!(reuse, A)
    end
    old_diagonal = optional_property(reuse, :diagonal)
    old_temporary = optional_property(reuse, :temporary)
    old_residual = optional_property(reuse, :residual)
    backend = matrix_backend(A)
    n = matrix_nrows(A)
    diagonal = zeros_reusing(
        old_diagonal, backend, Tv,
        n; reallocation_tracker = reallocation_tracker
    )
    if Tv <: Number
        temporary = zeros_reusing(
            old_temporary, backend, Tv, n;
            reallocation_tracker = reallocation_tracker
        )
        residual = zeros_reusing(
            old_residual, backend, Tv, n;
            reallocation_tracker = reallocation_tracker
        )
    else
        temporary = nothing
        residual = nothing
    end
    state = SPAI0State(
        diagonal, temporary, residual, config, scaling,
        backend, matrix_batch_size(A), n, nothing
    )
    return update_smoother!(state, A)
end

function update_smoother!(state::SPAI0State, A::StaticSparsityMatrixCSR)
    require_smoother_size_and_backend(state, A, "SPAI0")
    n = matrix_nrows(A)
    state.sweep = spai0_sweep(A)
    kernel! = spai0_setup_kernel!(
        matrix_backend(A), matrix_kernel_block_size(A)
    )
    kernel!(
        state.diagonal, A.rowptr, A.colval, A.nzval, smoother_damping(state),
        state.scaling, n; ndrange = n
    )
    return state
end

function update_smoother!(
        state::SPAI0State{D},
        A::StaticSparsityMatrixCSR{Tv, Ti, <:Vector, <:Vector, <:Vector}
    ) where {D <: Vector, Tv, Ti}
    require_smoother_size_and_backend(state, A, "SPAI0")
    diagonal = state.diagonal
    damping = smoother_damping(state)
    scaling = state.scaling
    foreach_cpu_row(matrix_nrows(A), matrix_batch_size(A)) do i
        @inbounds diagonal[i] = jacobi_row_inverse(A.rowptr, A.colval, A.nzval, i, damping, scaling)
    end
    return state
end

function apply!(x::Vector, state::SPAI0State{D}, b::Vector) where {D <: Vector}
    require_apply_dimensions(x, state, b)
    diagonal = state.diagonal
    foreach_cpu_row(length(x), state.block_size) do i
        @inbounds x[i] = diagonal[i] * b[i]
    end
    return x
end

function apply_correction!(
        x::Vector, state::SPAI0State{D},
        residual::Vector
    ) where {D <: Vector}
    diagonal = state.diagonal
    foreach_cpu_row(length(x), state.block_size) do i
        @inbounds x[i] += diagonal[i] * residual[i]
    end
    return x
end

function apply!(x::AbstractVector, state::SPAI0State, b::AbstractVector)
    require_apply_dimensions(x, state, b)
    ensure_smoother_work!(state, b)
    backend = state.backend
    n = length(x)
    same_backend(KernelAbstractions.get_backend(x), backend) ||
        throw(ArgumentError("output and smoother must use the same backend"))
    kernel! = spai0_apply_kernel!(backend, state.block_size)
    kernel!(x, b, state.diagonal, n; ndrange = n)
    return x
end

function apply_correction!(x, state::SPAI0State, residual)
    backend = state.backend
    kernel! = spai0_apply_kernel!(backend, state.block_size)
    kernel!(state.temporary, residual, state.diagonal, length(x); ndrange = length(x))
    axpy!(
        x, state.temporary, one(smoother_damping(state)), backend,
        state.block_size
    )
    return x
end


function smooth_result!(
        x, A::StaticSparsityMatrixCSR, b, state::SPAI0State, steps::Int;
        residual = nothing, zero_initial::Bool = false
    )
    ensure_smoother_work!(state, b)
    backend = matrix_backend(A)
    kernel_block_size = matrix_kernel_block_size(A)
    n = matrix_nrows(A)
    residual_step! = spai0_residual_step_kernel!(backend, kernel_block_size)
    zero_step! = spai0_zero_residual_step_kernel!(backend, kernel_block_size)
    start = 1
    if !isnothing(residual)
        if zero_initial
            zero_step!(x, residual, state.diagonal, n; ndrange = n)
        else
            residual_step!(x, x, residual, state.diagonal, n; ndrange = n)
        end
        steps == 1 && return x
        start = 2
    end
    src, dst = x, state.temporary
    for _ in start:steps
        smooth_once_to!(dst, src, A, b, state)
        src, dst = dst, src
    end
    return src
end

function spai0_step_cpu!(dst, src, A, b, diagonal)
    foreach_cpu_row(matrix_nrows(A), matrix_batch_size(A)) do i
        value = b[i]
        @inbounds @simd for k in A.rowptr[i]:(A.rowptr[i + 1] - 1)
            value -= A.nzval[k] * src[A.colval[k]]
        end
        @inbounds dst[i] = src[i] + diagonal[i] * value
    end
    return dst
end

function smooth_result!(
        x::Vector,
        A::StaticSparsityMatrixCSR{Tv, Ti, <:Vector, <:Vector, <:Vector},
        b::Vector, state::SPAI0State{D}, steps::Int;
        residual = nothing, zero_initial::Bool = false
    ) where {Tv, Ti, D <: Vector}
    start = 1
    diagonal = state.diagonal
    if !isnothing(residual)
        if zero_initial
            foreach_cpu_row(matrix_nrows(A), state.block_size) do i
                @inbounds x[i] = diagonal[i] * residual[i]
            end
        else
            foreach_cpu_row(matrix_nrows(A), state.block_size) do i
                @inbounds x[i] += diagonal[i] * residual[i]
            end
        end
        steps == 1 && return x
        start = 2
    end
    src, dst = x, state.temporary
    for _ in start:steps
        spai0_step_cpu!(dst, src, A, b, diagonal)
        src, dst = dst, src
    end
    return src
end

function smooth_level!(
        x, A::StaticSparsityMatrixCSR, b, state::SPAI0State, steps::Int;
        residual = nothing, zero_initial::Bool = false
    )
    result = smooth_result!(
        x, A, b, state, steps;
        residual = residual, zero_initial = zero_initial
    )
    return copy_result!(x, result)
end

function smooth_once_to!(dst, src, A::StaticSparsityMatrixCSR, b, state::SPAI0State)
    sweep = eltype(dst) === eltype(src) === eltype(b) === eltype(A) ? state.sweep : nothing
    d = state.diagonal
    if !isnothing(sweep) && sweep.lanes > 1
        spai0_subgroup_sweep!(dst, nothing, src, b, d, A, sweep.workgroup, Val(sweep.lanes), Val(:post))
        return dst
    end
    n = matrix_nrows(A)
    workgroup = isnothing(sweep) ? matrix_kernel_block_size(A) : sweep.workgroup
    kernel! = spai0_step_kernel!(matrix_backend(A), workgroup)
    kernel!(
        dst, src, b, d, A.rowptr, A.colval, A.nzval,
        n; ndrange = n
    )
    return dst
end

function smooth_once_to!(
        dst::Vector, src::Vector,
        A::StaticSparsityMatrixCSR{Tv, Ti, <:Vector, <:Vector, <:Vector},
        b::Vector, state::SPAI0State{D}
    ) where {Tv, Ti, D <: Vector}
    return spai0_step_cpu!(dst, src, A, b, state.diagonal)
end

function zero_smooth_residual!(
        x, residual, A::StaticSparsityMatrixCSR, b,
        state::SPAI0State
    )
    sweep = eltype(x) === eltype(residual) === eltype(b) === eltype(A) ? state.sweep : nothing
    n = matrix_nrows(A)
    d = state.diagonal
    backend = matrix_backend(A)
    if !isnothing(sweep) && sweep.lanes > 1
        lanes, workgroup = Val(sweep.lanes), sweep.workgroup
        if sweep.split_zero
            # Form D*b once on these levels and reuse it for every matrix entry.
            scale! = spai0_apply_kernel!(backend, workgroup)
            scale!(x, b, d, n; ndrange = n)
            spai0_subgroup_sweep!(nothing, residual, x, b, d, A, workgroup, lanes, Val(:residual))
        else
            spai0_subgroup_sweep!(x, residual, nothing, b, d, A, workgroup, lanes, Val(:zero))
        end
        return residual
    end
    workgroup = isnothing(sweep) ? matrix_kernel_block_size(A) : sweep.workgroup
    kernel! = zero_spai0_residual_kernel!(backend, workgroup)
    kernel!(
        x, residual, b, d, A.rowptr, A.colval, A.nzval,
        n; ndrange = n
    )
    return residual
end


function zero_smooth_residual!(
        x::Vector, residual::Vector,
        A::StaticSparsityMatrixCSR{Tv, Ti, <:Vector, <:Vector, <:Vector},
        b::Vector, state::SPAI0State{D}
    ) where {Tv, Ti, D <: Vector}
    diagonal = state.diagonal
    foreach_cpu_row(matrix_nrows(A), state.block_size) do i
        ax = zero(eltype(residual))
        @inbounds @simd for k in A.rowptr[i]:(A.rowptr[i + 1] - 1)
            j = A.colval[k]
            ax += A.nzval[k] * convert(eltype(x), diagonal[j] * b[j])
        end
        @inbounds begin
            x[i] = diagonal[i] * b[i]
            residual[i] = b[i] - ax
        end
    end
    return residual
end
