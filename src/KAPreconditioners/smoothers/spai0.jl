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
            ax += av[k] * d[j] * b[j]
        end
        @inbounds begin
            x[i] = d[i] * b[i]
            residual[i] = b[i] - ax
        end
    end
end

@kernel function spai0_subgroup_kernel!(
        x, residual, @Const(src), @Const(b), @Const(d),
        @Const(rp), @Const(cv), @Const(av), n,
        ::Val{Lanes}, ::Val{Stage}
    ) where {Lanes, Stage}
    index = Int32(@index(Global, Linear)) - Int32(1)
    row, lane = divrem(index, Int32(Lanes))
    row += Int32(1)
    product = zero(eltype(b))
    @inbounds if row <= n
        for k in (rp[row] + lane):Int32(Lanes):(rp[row + 1] - Int32(1))
            col = cv[k]
            if Stage === :zero
                product = muladd(av[k] * d[col], b[col], product)
            else
                product = muladd(av[k], src[col], product)
            end
        end
    end
    # Including the padded rows keeps every lane active for the shuffles.
    for bit in (trailing_zeros(Lanes) - 1):-1:0
        product += KernelAbstractions.KI.shfl_xor(product, Int32(1) << bit)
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

spai0_sweep_lanes(A) = 0

function spai0_sweep_lanes(A::StaticSparsityMatrixCSR{T, Int32}) where {T <: Union{Float32, Float64}}
    backend = matrix_backend(A)
    backend isa KernelAbstractions.CPU && return 0
    KI = KernelAbstractions.KI
    KI.supports_linear_subgroups(backend) && KI.supports_shuffle(backend, T) || return 0
    subgroup_size = KI.sub_group_size(backend)
    ispow2(subgroup_size) && subgroup_size <= 128 || return 0
    min(KI.max_work_group_size(backend), first(KI.max_work_group_dims(backend))) >= 128 || return 0
    n, entries = matrix_nrows(A), matrix_nonzeros(A)
    # Short rows use one lane. Smaller, denser levels benefit from more
    # lanes per row to expose parallelism with fewer rows in flight.
    lanes = if entries <= 512 || entries <= 9n
        1
    elseif entries >= 3_000_000
        4
    elseif entries >= 1_000_000
        8
    elseif entries >= 20_000
        16
    else
        8
    end
    lanes = min(lanes, subgroup_size)
    n <= (typemax(Int32) - 128) ÷ lanes && entries <= typemax(Int32) - lanes || return 0
    rows_per_group = lanes == 1 ? 32 : 128 ÷ lanes
    cld(n, rows_per_group) <= first(KI.max_num_groups(backend)) || return 0
    return lanes
end

spai0_sweep_lanes(state, A, ::Type{T}) where {T} = 0

function spai0_sweep_lanes(state, A::StaticSparsityMatrixCSR{T, Int32}, ::Type{T}) where {T}
    return state.sweep_lanes
end

function spai0_subgroup_sweep!(x, residual, src, b, d, A, ::Val{Lanes}, stage) where {Lanes}
    workgroup = 128
    n = matrix_nrows(A)
    ndrange = cld(n, workgroup ÷ Lanes) * workgroup
    kernel! = spai0_subgroup_kernel!(matrix_backend(A), workgroup)
    kernel!(
        x, residual, src, b, d, A.rowptr, A.colval, A.nzval,
        Int32(n), Val(Lanes), stage; ndrange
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
        backend, matrix_batch_size(A), n, 0
    )
    return update_smoother!(state, A)
end

function update_smoother!(state::SPAI0State, A::StaticSparsityMatrixCSR)
    require_smoother_size_and_backend(state, A, "SPAI0")
    n = matrix_nrows(A)
    state.sweep_lanes = spai0_sweep_lanes(A)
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
    step! = spai0_step_kernel!(backend, kernel_block_size)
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
        step!(
            dst, src, b, state.diagonal, A.rowptr, A.colval, A.nzval,
            n; ndrange = n
        )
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
    lanes = eltype(dst) === eltype(src) === eltype(b) ? spai0_sweep_lanes(state, A, eltype(b)) : 0
    d = state.diagonal
    if lanes > 1
        spai0_subgroup_sweep!(dst, nothing, src, b, d, A, Val(lanes), Val(:post))
        return dst
    end
    n = matrix_nrows(A)
    workgroup = lanes == 1 ? 32 : matrix_kernel_block_size(A)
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
    lanes = eltype(x) === eltype(residual) === eltype(b) ? spai0_sweep_lanes(state, A, eltype(b)) : 0
    n = matrix_nrows(A)
    d = state.diagonal
    backend = matrix_backend(A)
    if lanes > 1
        if matrix_nonzeros(A) >= 1_000_000
            # Form D*b once on these levels and reuse it for every matrix entry.
            scale! = spai0_apply_kernel!(backend, 128)
            scale!(x, b, d, n; ndrange = n)
            spai0_subgroup_sweep!(nothing, residual, x, b, d, A, Val(lanes), Val(:residual))
        else
            spai0_subgroup_sweep!(x, residual, nothing, b, d, A, Val(lanes), Val(:zero))
        end
        return residual
    end
    workgroup = lanes == 1 ? 32 : matrix_kernel_block_size(A)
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
            ax += A.nzval[k] * diagonal[j] * b[j]
        end
        @inbounds begin
            x[i] = diagonal[i] * b[i]
            residual[i] = b[i] - ax
        end
    end
    return residual
end
