function same_pattern(H::AMGHierarchy, A::StaticSparsityMatrixCSR; check_device::Bool = false)
    matrix_nrows(A) == size(H, 1) || return false
    matrix_ncols(A) == size(H, 2) || return false
    matrix_nonzeros(A) == length(H.pattern_colval) || return false
    if A.rowptr isa Array && A.colval isa Array &&
            H.pattern_rowptr isa Array && H.pattern_colval isa Array
        same_prefix(A.rowptr, H.pattern_rowptr, matrix_nrows(A) + 1) ||
            return false
        return same_prefix(A.colval, H.pattern_colval, matrix_nonzeros(A))
    end
    if check_device
        same_backend(matrix_backend(A), H.backend) || return false
        return pmis_vectors_match(A.rowptr, H.pattern_rowptr) &&
            pmis_vectors_match(A.colval, H.pattern_colval)
    end
    # Device comparison would force a host synchronization. Length and dimensions
    # are checked here; callers changing the finest pattern should use :none.
    return true
end

function galerkin!(coarse::StaticSparsityMatrixCSR, fine::StaticSparsityMatrixCSR, P::Prolongation, G::GalerkinMap)
    number_of_nonzeros = matrix_nonzeros(coarse)
    k! = galerkin_kernel!(
        matrix_backend(fine), matrix_kernel_block_size(fine)
    )
    k!(
        coarse.nzval, fine.nzval, P.nzval, G.offsets, G.p_left, G.a_index,
        G.p_right, number_of_nonzeros; ndrange = number_of_nonzeros
    )
    return coarse
end

function galerkin!(
        coarse::StaticSparsityMatrixCSR{Tv, Ti, <:Vector, <:Vector, <:Vector},
        fine::StaticSparsityMatrixCSR{Tv, Ti, <:Vector, <:Vector, <:Vector},
        P::Prolongation, G::GalerkinMap
    ) where {Tv, Ti}
    foreach_cpu_row(matrix_nonzeros(coarse), matrix_batch_size(coarse)) do k
        @inbounds coarse.nzval[k] = galerkin_map_value(
            fine.nzval, P.nzval, G.offsets, G.p_left, G.a_index, G.p_right, k, zero(Tv)
        )
    end
    return coarse
end

function update_cpu_prolongation!(
        P, A::StaticSparsityMatrixCSR{Tv, Ti}, cf, cmap, strong,
        interpolation, workspace
    ) where {Tv, Ti}
    n = matrix_nrows(A)
    scratch_cols = if isnothing(workspace)
        [Ti[] for _ in 1:Threads.maxthreadid()]
    else
        workspace.interpolation_cols
    end
    scratch_vals = if isnothing(workspace)
        [Tv[] for _ in 1:Threads.maxthreadid()]
    else
        workspace.interpolation_vals
    end
    foreach_cpu_row(n, 128) do i
        firstp, lastp = P.rowptr[i], P.rowptr[i + 1] - 1
        firstp > lastp && return
        if cf[i] == 1
            @inbounds P.nzval[firstp] = one(Tv)
            return
        end
        # Short rows and single retained columns need no candidate workspace.
        if lastp == firstp || A.rowptr[i + 1] - A.rowptr[i] <= 16
            update_interpolation_row!(
                P.nzval, P.rowptr, P.colval, A.rowptr, A.colval, A.nzval,
                cf, cmap, strong, interpolation isa ExtendedIInterpolation,
                interpolation.rescale, i
            )
            return
        end
        tid = Threads.threadid()
        cols, vals = scratch_cols[tid], scratch_vals[tid]
        # Compute all candidates together, reading only the diagonals they need
        # instead of scanning the entire matrix before updating interpolation.
        candidate_weights!(cols, vals, A, i, cf, cmap, strong, A, interpolation)
        original_sum = sum(vals)
        kept_sum = zero(Tv)
        @inbounds for pidx in firstp:lastp
            q = candidate_index(cols, P.colval[pidx])
            value = iszero(q) ? zero(Tv) : vals[q]
            P.nzval[pidx] = value
            kept_sum += value
        end
        if interpolation.rescale && !iszero(kept_sum)
            scale = original_sum / kept_sum
            @inbounds for pidx in firstp:lastp
                P.nzval[pidx] *= scale
            end
        end
    end
    return P
end

function update_prolongation!(
        level::AMGLevel,
        interpolation::Union{ExtendedIInterpolation, ClassicalInterpolation, TwoStageExtendedIInterpolation},
        workspace = nothing
    )
    A, P = level.A, level.P
    isnothing(P) && return level
    if !isnothing(level.aggressive)
        update_aggressive_prolongation!(level, interpolation)
        return level
    end
    if matrix_backend(A) isa KernelAbstractions.CPU &&
            A.nzval isa Vector && A.rowptr isa Vector && A.colval isa Vector
        update_cpu_prolongation!(
            P, A, level.cf, level.coarse_map, level.strength, interpolation, workspace
        )
        return level
    end
    n = matrix_nrows(A)
    k! = update_interpolation_p_kernel!(matrix_backend(A), matrix_kernel_block_size(A))
    k!(
        P.nzval, P.rowptr, P.colval, A.rowptr, A.colval, A.nzval,
        level.cf, level.coarse_map, level.strength,
        interpolation isa ExtendedIInterpolation, interpolation.rescale,
        n; ndrange = n
    )
    return level
end

update_prolongation!(level::AMGLevel, ::ConstantInterpolation, workspace = nothing) = level

function reset_solve_history!(H::AMGHierarchy)
    H.last_iterations = 0
    H.last_residual = Inf
    return H
end

function numeric_reset!(
        H::AMGHierarchy, A::StaticSparsityMatrixCSR,
        mode::Symbol
    )
    mode in (:operators, :sparsity) || throw(
        ArgumentError(
            "numeric reset mode must be :operators or :sparsity"
        )
    )
    copy_matrix_values!(H.levels[1].A, A)
    update_level_smoother!(H.levels[1].smoother, H.levels[1].A, H.options)
    for l in 1:(length(H.levels) - 1)
        level = H.levels[l]
        if mode == :sparsity
            update_prolongation!(
                level, interpolation_for_level(H.options, l), H.workspace
            )
        end
        next = H.levels[l + 1]
        galerkin!(next.A, level.A, level.P, level.Pt, level.galerkin, H.workspace)
        update_level_smoother!(next.smoother, next.A, H.options)
    end
    coarse = H.levels[end]
    isnothing(coarse.coarse_solver) || update_coarse_solver!(coarse.coarse_solver, coarse.A)
    synchronize_backend(H.backend)
    return reset_solve_history!(H)
end

function replace_hierarchy!(H::AMGHierarchy, fresh::AMGHierarchy)
    H.levels = fresh.levels
    H.workspace = fresh.workspace
    H.options = fresh.options
    H.backend = fresh.backend
    H.block_size = fresh.block_size
    H.pattern_rowptr = fresh.pattern_rowptr
    H.pattern_colval = fresh.pattern_colval
    H.pending_replaced_storage = fresh.pending_replaced_storage
    return reset_solve_history!(H)
end

"""
Backend hook invoked after symbolic hierarchy rebuilds have accumulated enough
replaced device storage. Accelerators whose array storage is released by host
finalizers can collect those wrappers and release allocator cache here.
"""
release_replaced_backend_storage!(backend) = nothing
replaced_backend_storage_cleanup_threshold(backend) = 0

function rebuild_memory!(H::AMGHierarchy, host_finest = nothing)
    # The finest graph is fixed by the discretization. Rebuild all strength,
    # splitting, interpolation, and coarse symbolic data, but retain level 1's
    # structural arrays. Host setup receives a staged copy; PMIS uses finest.
    finest = H.levels[1].A
    replaced_bytes = Ref(0)
    H.levels = build_hierarchy(
        finest, H.options; reuse_levels = H.levels,
        workspace = H.workspace, host_finest = host_finest,
        reuse_finest_structure = true,
        reallocation_tracker = replaced_bytes
    )
    H.pending_replaced_storage += replaced_bytes[]
    cleanup_threshold = replaced_backend_storage_cleanup_threshold(H.backend)
    if H.pending_replaced_storage > 0 &&
            H.pending_replaced_storage >= cleanup_threshold
        release_replaced_backend_storage!(H.backend)
        H.pending_replaced_storage = 0
    end
    H.block_size = matrix_batch_size(H.levels[1].A)
    return reset_solve_history!(H)
end

function partial_reset_cutoff(
        H::AMGHierarchy, n_levels_partial_keep::Integer,
        n_partial_keep::Integer
    )
    n_levels_partial_keep >= 0 ||
        throw(ArgumentError("n_levels_partial_keep must be non-negative"))
    (n_partial_keep == -1 || n_partial_keep > 0) ||
        throw(ArgumentError("n_partial_keep must be -1 or positive"))
    nlevels = length(H.levels)
    cutoff = min(n_levels_partial_keep, nlevels) + 1
    if n_partial_keep > 0
        for (i, level) in enumerate(H.levels)
            if matrix_nrows(level.A) < n_partial_keep
                cutoff = min(cutoff, i)
                break
            end
        end
    end
    return Int(cutoff)
end

function partial_reset!(
        H::AMGHierarchy, A::StaticSparsityMatrixCSR, reuse::Symbol,
        n_levels_partial_keep::Integer, n_partial_keep::Integer
    )
    cutoff = partial_reset_cutoff(H, n_levels_partial_keep, n_partial_keep)
    check_device = H.options.coarsening isa PMIS && 1 < cutoff <= length(H.levels)
    same_pattern(H, A; check_device) ||
        throw(ArgumentError("reuse=$reuse requires an unchanged CSR pattern"))
    same_backend(matrix_backend(A), H.backend) ||
        throw(ArgumentError("matrix and hierarchy must use the same backend"))
    mode = reuse == :partial_operators ? :operators : :sparsity
    if cutoff > length(H.levels)
        return numeric_reset!(H, A, mode)
    elseif cutoff == 1
        return memory_reset!(H, A)
    end
    copy_matrix_values!(H.levels[1].A, A)
    for l in 1:(cutoff - 1)
        level = H.levels[l]
        update_level_smoother!(level.smoother, level.A, H.options)
        mode == :sparsity && update_prolongation!(
            level, interpolation_for_level(H.options, l), H.workspace
        )
        galerkin!(H.levels[l + 1].A, level.A, level.P, level.Pt, level.galerkin, H.workspace)
    end
    old_levels = H.levels
    cutoff_matrix = old_levels[cutoff].A
    host_cutoff = if H.options.coarsening isa PMIS
        nothing
    elseif H.backend isa KernelAbstractions.CPU
        cutoff_matrix
    else
        host_csr(cutoff_matrix)
    end
    replaced_bytes = Ref(0)
    H.levels = build_hierarchy(
        cutoff_matrix, H.options; reuse_levels = old_levels,
        workspace = H.workspace, host_finest = host_cutoff,
        reuse_finest_structure = true,
        prefix_levels = old_levels[1:(cutoff - 1)],
        reallocation_tracker = replaced_bytes
    )
    H.pending_replaced_storage += replaced_bytes[]
    cleanup_threshold = replaced_backend_storage_cleanup_threshold(H.backend)
    if H.pending_replaced_storage > 0 &&
            H.pending_replaced_storage >= cleanup_threshold
        release_replaced_backend_storage!(H.backend)
        H.pending_replaced_storage = 0
    end
    synchronize_backend(H.backend)
    return reset_solve_history!(H)
end

const AMG_REUSE_MODES = (
    :operators, :sparsity, :partial_operators, :partial_sparsity, :memory, :none,
)

function validate_amg_reuse_mode(reuse::Symbol, galerkin_storage::Symbol)
    reuse in AMG_REUSE_MODES || throw(
        ArgumentError(
            "reuse must be :operators, :sparsity, :partial_operators, :partial_sparsity, :memory, or :none"
        )
    )
    if galerkin_storage == :none && !(reuse in (:memory, :sparsity))
        throw(ArgumentError("galerkin_storage=:none only supports reuse=:memory or :sparsity, got reuse=$reuse"))
    end
    return reuse
end

function validate_memory_reuse(H::AMGHierarchy, dimensions, nonzero_count)
    dimensions == size(H) || throw(
        DimensionMismatch(
            "matrix and hierarchy sizes differ"
        )
    )
    nonzero_count == matrix_nonzeros(H.levels[1].A) || throw(
        ArgumentError(
            "reuse=:memory requires an unchanged finest-level sparsity pattern"
        )
    )
    return nothing
end

function host_value_buffer(H::AMGHierarchy{Tv, Ti}, n::Integer) where {Tv, Ti}
    if H.backend isa KernelAbstractions.CPU
        return H.levels[1].A.nzval
    end
    stage = H.workspace.stage_matrix1
    values = if stage isa StaticSparsityMatrixCSR{
            Tv, Ti, <:Vector, <:Vector, <:Vector,
        }
        stage.nzval
    else
        Tv[]
    end
    resize!(values, Int(n))
    return values
end

function memory_reset!(H::AMGHierarchy{Tv, Ti}, A::StaticSparsityMatrixCSR) where {Tv, Ti}
    same_backend(matrix_backend(A), H.backend) ||
        throw(ArgumentError("matrix and hierarchy must use the same backend"))
    validate_memory_reuse(H, size(A), matrix_nonzeros(A))
    if H.options.coarsening isa PMIS && !same_pattern(H, A; check_device = true)
        throw(ArgumentError("reuse=:memory requires an unchanged finest-level sparsity pattern"))
    end
    finest = H.levels[1].A
    finest.nzval === A.nzval || copy_matrix_values!(finest, A)
    if H.options.coarsening isa PMIS
        return rebuild_memory!(H)
    elseif H.backend isa KernelAbstractions.CPU
        host_finest = finest
    else
        host_values = host_value_buffer(H, matrix_nonzeros(A))
        copyto!(host_values, 1, A.nzval, 1, matrix_nonzeros(A))
        host_finest = csr_matrix(
            H.pattern_rowptr, H.pattern_colval, host_values,
            matrix_nrows(A), matrix_ncols(A); block_size = H.block_size
        )
    end
    return rebuild_memory!(H, host_finest)
end

"""
    resetup_amg!(H, A, reuse=:operators)

Refresh a hierarchy for new coefficients.

* `:operators` preserves C/F splits, interpolation values, sparse patterns,
  and every array; Galerkin operators and all smoother coefficients are
  recomputed.
* `:sparsity` additionally recomputes the retained interpolation weights in
  place using the configured interpolation method.
* `:memory` refreshes symbolic data while recycling compatible hierarchy buffers.
  PMIS reuses the split and Galerkin storage where their inputs are unchanged.
  The finest sparsity pattern must be unchanged. Coefficients may alter
  strength, splitting, interpolation, and every coarse pattern.
* `:partial_operators` and `:partial_sparsity` retain the first
  `n_levels_partial_keep` levels (default 3), updating them as in `:operators`
  and `:sparsity`, respectively. `n_partial_keep` (default -1, disabled)
  can end the retained prefix sooner: the first level with a matrix size below
  that value is rebuilt. Remaining levels are rebuilt as in `:memory`.
* `:none` is a completely fresh setup and is useful as a reference baseline.

The first two modes retain the hierarchy arrays. With `galerkin_storage=:none`,
only `:memory` and `:sparsity` are supported.
"""
function resetup_amg!(
        H::AMGHierarchy, A::StaticSparsityMatrixCSR, reuse::Symbol = :operators;
        n_levels_partial_keep::Integer = 3,
        n_partial_keep::Integer = -1
    )
    validate_amg_reuse_mode(reuse, H.options.galerkin_storage)
    if reuse == :operators || reuse == :sparsity
        same_pattern(H, A) || throw(ArgumentError("reuse=$reuse requires an unchanged CSR pattern"))
        same_backend(matrix_backend(A), H.backend) ||
            throw(ArgumentError("matrix and hierarchy must use the same backend"))
    end
    if reuse == :operators
        @tic "operators" numeric_reset!(H, A, :operators)
    elseif reuse == :sparsity
        @tic "sparsity" numeric_reset!(H, A, :sparsity)
    elseif reuse == :memory
        @tic "memory" memory_reset!(H, A)
    elseif reuse == :partial_sparsity || reuse == :partial_operators
        @tic "partial_rebuild" partial_reset!(H, A, reuse, n_levels_partial_keep, n_partial_keep)
    else
        @tic "full reset" replace_hierarchy!(H, setup_amg(A, H.options))
    end
    return H
end

function resetup_amg!(
        H::AMGHierarchy{Tv, Ti}, A::SparseMatrixCSC,
        reuse::Symbol = :operators;
        n_levels_partial_keep::Integer = 3,
        n_partial_keep::Integer = -1
    ) where {Tv, Ti}
    validate_amg_reuse_mode(reuse, H.options.galerkin_storage)
    eltype(A) === Tv || throw(ArgumentError("matrix value type must match the hierarchy"))
    if reuse == :memory && !(H.options.coarsening isa PMIS)
        validate_memory_reuse(H, size(A), nnz(A))
        finest = H.levels[1].A
        host_values = host_value_buffer(H, nnz(A))
        copy_csc_values_to_csr!(
            host_values, A, H.pattern_rowptr,
            H.workspace.ti1
        )
        H.backend isa KernelAbstractions.CPU ||
            copyto!(finest.nzval, 1, host_values, 1, nnz(A))
        host_finest = csr_matrix(
            H.pattern_rowptr, H.pattern_colval, host_values,
            size(A, 1), size(A, 2); block_size = H.block_size
        )
        rebuild_memory!(H, host_finest)
    else
        C = csr_matrix(A; backend = H.backend, block_size = H.block_size, index_type = Ti)
        resetup_amg!(H, C, reuse; n_levels_partial_keep, n_partial_keep)
    end
    return H
end

resetup_amg!(
    H::AMGHierarchy, A; reuse::Symbol = :operators,
    n_levels_partial_keep::Integer = 3,
    n_partial_keep::Integer = -1
) =
    resetup_amg!(H, A, reuse; n_levels_partial_keep, n_partial_keep)
