# A CSR view of the two products: A*P and P'*B. The transpose shares P's
# values through p_indices, so numeric reuse always sees the current weights.
galerkin_graph(A::Union{StaticSparsityMatrixCSR, Prolongation}) = (A.rowptr, A.colval)
galerkin_graph(Pt::TransposeMap) = (Pt.offsets, Pt.fine_rows)

@kernel function galerkin_pair_counts!(counts, @Const(lrp), @Const(lcv), @Const(rrp))
    i = @index(Global)
    @inbounds begin
        count = 0
        for l in lrp[i]:(lrp[i + 1] - 1)
            j = lcv[l]
            count += rrp[j + 1] - rrp[j]
        end
        counts[i + 1] = count
        i == 1 && (counts[1] = 1)
    end
end

@kernel function galerkin_pair_columns!(
        columns, counts, @Const(slots), @Const(lrp), @Const(lcv), @Const(rrp), @Const(rcv)
    )
    i = @index(Global)
    @inbounds begin
        first = pos = slots[i]
        for l in lrp[i]:(lrp[i + 1] - 1)
            j = lcv[l]
            for r in rrp[j]:(rrp[j + 1] - 1)
                columns[pos] = rcv[r]
                pos += 1
            end
        end
        pmis_heapsort_row!(columns, first, pos - 1)
        previous = zero(eltype(columns))
        count = 0
        # Compact unique columns into the start of each row's scratch range.
        for q in first:(pos - 1)
            col = columns[q]
            if col != previous
                columns[first + count] = col
                count += 1
                previous = col
            end
        end
        counts[i + 1] = count
    end
end

@kernel function galerkin_pack_columns!(cv, @Const(rp), @Const(columns), @Const(slots))
    i = @index(Global)
    @inbounds for q in rp[i]:(rp[i + 1] - 1)
        cv[q] = columns[slots[i] + (q - rp[i])]
    end
end

function galerkin_cpu_markers!(workspace, ::Type{Ti}, ncols, nrows) where {Ti}
    workers = Threads.nthreads() > 1 && nrows >= 4_096 ? Threads.maxthreadid() : 1
    n = ncols * workers
    if CAN_RESIZE_SHARED_ARRAY
        resize!(workspace.markers, n)
    elseif length(workspace.markers) != n
        # A previously reshaped Array cannot be resized on Julia 1.10.
        workspace.markers = Vector{Ti}(undef, n)
    end
    return reshape(workspace.markers, ncols, workers)
end

function galerkin_pair_columns_cpu!(cols, markers, lrp, lcv, rrp, rcv, i, tid)
    empty!(cols)
    count = 0
    @inbounds for l in lrp[i]:(lrp[i + 1] - 1)
        j = lcv[l]
        count += rrp[j + 1] - rrp[j]
        for r in rrp[j]:(rrp[j + 1] - 1)
            col = rcv[r]
            if markers[col, tid] != i
                markers[col, tid] = i
                push!(cols, col)
            end
        end
    end
    return count
end

function galerkin_pair_pattern(backend::KernelAbstractions.CPU, block, left, right, ncol, workspace)
    lrp, lcv = left
    rrp, rcv = right
    nrow, Ti = length(lrp) - 1, eltype(rcv)
    markers = galerkin_cpu_markers!(workspace, Ti, ncol, nrow)
    counts = resize!(workspace.int2, nrow)
    slots = Vector{Int}(undef, nrow + 1)
    slots[1] = 1
    fill!(markers, 0)
    with_setup_rows(nrow) do i, tid
        cols = workspace.galerkin_cols[tid]
        @inbounds slots[i + 1] = galerkin_pair_columns_cpu!(cols, markers, lrp, lcv, rrp, rcv, i, tid)
        @inbounds counts[i] = length(cols)
    end
    pmis_index_limit(Ti, sum(counts))
    rp = Vector{Ti}(undef, nrow + 1)
    rp[1] = one(Ti)
    @inbounds for i in 1:nrow
        rp[i + 1] = rp[i] + counts[i]
    end
    cv = Vector{Ti}(undef, rp[end] - 1)
    fill!(markers, 0)
    with_setup_rows(nrow) do i, tid
        cols = workspace.galerkin_cols[tid]
        galerkin_pair_columns_cpu!(cols, markers, lrp, lcv, rrp, rcv, i, tid)
        sort!(cols; alg = QuickSort)
        @inbounds copyto!(cv, rp[i], cols, 1, length(cols))
    end
    cumsum!(slots, slots)
    return rp, cv, slots, slots[end] - 1
end

function galerkin_pair_pattern(backend, block, left, right, ncol, workspace)
    lrp, lcv = left
    rrp, rcv = right
    nrow, Ti = length(lrp) - 1, eltype(rcv)
    counts = KernelAbstractions.allocate(backend, Int, nrow + 1)
    slots = similar(counts)
    galerkin_pair_counts!(backend, block)(counts, lrp, lcv, rrp; ndrange = nrow)
    terms = pmis_scan!(slots, counts, backend)
    # Only column candidates are needed for symbolic setup. Release this
    # temporary after packing, including when the hierarchy keeps the maps.
    columns = KernelAbstractions.allocate(backend, Ti, terms)
    galerkin_pair_columns!(backend, block)(columns, counts, slots, lrp, lcv, rrp, rcv; ndrange = nrow)
    scan = similar(counts)
    nz = pmis_index_limit(Ti, pmis_scan!(scan, counts, backend))
    rp = pmis_offsets(Ti, scan, backend, block, nothing, nothing)
    cv = KernelAbstractions.allocate(backend, Ti, nz)
    galerkin_pack_columns!(backend, block)(cv, rp, columns, slots; ndrange = nrow)
    return rp, cv, slots, terms
end

function galerkin_pair_matrix(A, rp, cv, ncol, old, tracker)
    backend = matrix_backend(A)
    if !isnothing(old)
        rp = copy_reusing(old.rowptr, rp, backend; reallocation_tracker = tracker)
        cv = copy_reusing(old.colval, cv, backend; reallocation_tracker = tracker)
    end
    values = pmis_buffer(optional_property(old, :nzval), backend, eltype(A), length(cv), tracker)
    return csr_matrix(
        rp, cv, values, length(rp) - 1, ncol; backend,
        block_size = matrix_batch_size(A), use_vendor_linalg = A.use_vendor_linalg
    )
end

@inline galerkin_left_index(::Nothing, q) = q
@inline galerkin_left_index(indices, q) = @inbounds indices[q]
@inline galerkin_left_value(values, i, ::Val{false}) = @inbounds values[i]
@inline galerkin_left_value(values, i, ::Val{true}) = @inbounds conj(values[i])

@inline function galerkin_map_row!(destinations, offsets, rp, cv, lrp, lcv, rrp, rcv, i, markers, tid)
    @inbounds begin
        base = rp[i]
        if !isnothing(markers)
            for q in base:(rp[i + 1] - 1)
                markers[cv[q], tid] = q
            end
        end
        pos = offsets[i]
        for l in lrp[i]:(lrp[i + 1] - 1)
            j = lcv[l]
            for r in rrp[j]:(rrp[j + 1] - 1)
                q = galerkin_target(markers, rp, cv, i, rcv[r], tid)
                destinations[pos] = q - base
                pos += one(pos)
            end
        end
    end
    return nothing
end

@kernel function galerkin_pair_map_fill!(
        destinations, @Const(offsets), @Const(rp), @Const(cv),
        @Const(lrp), @Const(lcv), @Const(rrp), @Const(rcv)
    )
    i = @index(Global)
    galerkin_map_row!(destinations, offsets, rp, cv, lrp, lcv, rrp, rcv, i, nothing, 0)
end

galerkin_max_row_length(rp) = maximum(diff(logical_backend_buffer(rp)); init = 0)

function galerkin_destination_type(rp)
    width = galerkin_max_row_length(rp)
    if width <= 256
        return UInt8
    elseif width <= 65_536
        return UInt16
    else
        return eltype(rp)
    end
end

galerkin_offset_type(::Type{Ti}, terms) where {Ti} = terms < typemax(Ti) ? Ti : Int

function galerkin_gather_types(block, nrow, nvalues, left, right, slots)
    # Each lane reads an independent output column. The chosen team sizes
    # only affect scheduling and do not require hardware subgroup operations.
    block >= 16 && nvalues >= max(32_768, 16 * nrow) || return nothing
    width = max(galerkin_max_row_length(left[1]), galerkin_max_row_length(right[1]))
    row_terms = galerkin_max_row_length(slots)
    width <= 65_536 && row_terms <= typemax(UInt32) || return nothing
    source = width <= 16 ? UInt8 : width <= 256 ? UInt16 : UInt32
    start = row_terms <= typemax(UInt8) ? UInt8 : row_terms <= typemax(UInt16) ? UInt16 : UInt32
    return start, source
end

@kernel function galerkin_pack!(
        starts, sources, @Const(rp), @Const(lrp), @Const(lcv), @Const(rrp),
        @Const(offsets), @Const(destinations)
    )
    i = @index(Global)
    @inbounds begin
        base, stop = rp[i], rp[i + 1]
        first = offsets[i]
        F, T = eltype(starts), eltype(sources)
        bits = 4 * sizeof(T)
        for q in base:(stop - 1)
            starts[q] = zero(F)
        end
        for pos in first:(offsets[i + 1] - 1)
            q = base + destinations[pos]
            starts[q] += one(F)
        end
        prefix = zero(F)
        for q in base:(stop - 1)
            count = starts[q]
            starts[q] = prefix
            prefix += count
        end
        pos = first
        first_left = lrp[i]
        for l in first_left:(lrp[i + 1] - 1)
            j = lcv[l]
            first_right = rrp[j]
            code = T(l - first_left) << bits
            for r in first_right:(rrp[j + 1] - 1)
                q = base + destinations[pos]
                sources[first + starts[q]] = code | T(r - first_right)
                starts[q] += one(F)
                pos += one(pos)
            end
        end
        # Filling advances each cursor to the start of the next column.
        for q in (stop - 1):-1:(base + 1)
            starts[q] = starts[q - 1]
        end
        if base < stop
            starts[base] = zero(F)
        end
    end
end

function galerkin_product_map(backend, block, graph, ncol, left, right, slots, terms, old, workspace, tracker)
    rp, cv = graph
    nrow, nvalues = length(rp) - 1, length(cv)
    host = backend isa KernelAbstractions.CPU
    packed = host ? nothing : galerkin_gather_types(block, nrow, nvalues, left, right, slots)
    O = galerkin_offset_type(eltype(rp), terms)
    offsets = pmis_offsets(O, slots, backend, block, optional_property(old, :offsets), tracker)
    scatter = isnothing(packed)
    old_destinations = old isa GalerkinProductMap ? old.destinations : nothing
    destinations = pmis_buffer(scatter ? old_destinations : nothing, backend, galerkin_destination_type(rp), terms, tracker)
    args = (destinations, offsets, rp, cv, left..., right...)
    if host
        markers = galerkin_cpu_markers!(workspace, eltype(rp), ncol, nrow)
        with_setup_rows(nrow) do i, tid
            galerkin_map_row!(args..., i, markers, tid)
        end
    else
        galerkin_pair_map_fill!(backend, block)(args...; ndrange = nrow)
    end
    old_gather = old isa GalerkinGatherMap ? old : nothing
    if scatter
        if !isnothing(old_gather)
            mark_backend_reallocation!(tracker, backend_buffer_bytes(old.starts) + backend_buffer_bytes(old.sources))
        end
        return GalerkinProductMap(offsets, destinations)
    end
    mark_backend_reallocation!(tracker, backend_buffer_bytes(old_destinations))
    F, T = packed
    starts = pmis_buffer(optional_property(old_gather, :starts), backend, F, nvalues, tracker)
    sources = pmis_buffer(optional_property(old_gather, :sources), backend, T, terms, tracker)
    galerkin_pack!(backend, block)(starts, sources, rp, left..., right[1], offsets, destinations; ndrange = nrow)
    return GalerkinGatherMap(offsets, starts, sources)
end

@inline function galerkin_accumulate_mapped!(
        out, base, stride, lrp, lcv, rrp, lv, rv, indices, conjugate, offsets, destinations, i
    )
    pos = @inbounds offsets[i]
    @inbounds for l in lrp[i]:(lrp[i + 1] - 1)
        j = lcv[l]
        value = galerkin_left_value(lv, galerkin_left_index(indices, l), conjugate)
        for r in rrp[j]:(rrp[j + 1] - 1)
            q = base + stride * destinations[pos]
            out[q] += value * rv[r]
            pos += one(pos)
        end
    end
    return nothing
end

@inline function galerkin_mapped_row!(out, rp, lrp, lcv, rrp, lv, rv, indices, conjugate, offsets, destinations, i)
    base = @inbounds rp[i]
    @inbounds for q in base:(rp[i + 1] - 1)
        out[q] = zero(eltype(out))
    end
    return galerkin_accumulate_mapped!(
        out, base, one(base), lrp, lcv, rrp, lv, rv, indices, conjugate, offsets, destinations, i
    )
end

@kernel function galerkin_mapped_numeric!(
        out, @Const(rp), @Const(lrp), @Const(lcv), @Const(rrp), @Const(lv),
        @Const(rv), @Const(indices), conjugate, @Const(offsets), @Const(destinations)
    )
    i = @index(Global)
    galerkin_mapped_row!(out, rp, lrp, lcv, rrp, lv, rv, indices, conjugate, offsets, destinations, i)
end

# Dense private accumulators in shared memory avoid repeatedly updating the
# global value buffer. Each work item owns one row and its own scratch slots.
@kernel function galerkin_shared!(
        out, @Const(rp), @Const(lrp), @Const(lcv), @Const(rrp), @Const(lv), @Const(rv),
        @Const(indices), conjugate, @Const(offsets), @Const(destinations), ::Val{B}, ::Val{W}
    ) where {B, W}
    i = @index(Global)
    lane = @index(Local)
    accum = @localmem eltype(out) (B * W,)
    @inbounds begin
        base = rp[i]
        width = rp[i + 1] - base
        if width <= W
            for q in 0:(width - 1)
                accum[lane + B * q] = zero(eltype(out))
            end
            galerkin_accumulate_mapped!(
                accum, lane, typeof(lane)(B), lrp, lcv, rrp, lv, rv, indices, conjugate, offsets, destinations, i
            )
            for q in 0:(width - 1)
                out[base + q] = accum[lane + B * q]
            end
        else
            galerkin_mapped_row!(
                out, rp, lrp, lcv, rrp, lv, rv, indices, conjugate, offsets, destinations, i
            )
        end
    end
end

function galerkin_product!(backend, block, out, rp, nvalues, left, rrp, lv, rv, indices, conjugate, M::GalerkinProductMap)
    args = (out, rp, left..., rrp, lv, rv, indices, conjugate, M.offsets, M.destinations)
    nrow = length(rp) - 1
    if backend isa KernelAbstractions.CPU
        with_setup_rows(nrow) do i, _
            galerkin_mapped_row!(args..., i)
        end
    elseif eltype(out) <: Union{Float32, Float64} && nrow >= 16_384 && nvalues <= 16 * nrow
        width = nvalues <= 10 * nrow ? 16 : 32
        workers = min(block, 2_048 ÷ width) # At most 16 KiB of local memory.
        galerkin_shared!(backend, workers)(args..., Val(workers), Val(width); ndrange = nrow)
    else
        galerkin_mapped_numeric!(backend, block)(args...; ndrange = nrow)
    end
    return out
end

@kernel function galerkin_gather!(
        out, @Const(rp), @Const(lrp), @Const(lcv), @Const(rrp), @Const(lv), @Const(rv),
        @Const(indices), conjugate, @Const(offsets), @Const(starts), @Const(sources), team
    )
    lane, i = @index(Global, NTuple)
    @inbounds begin
        base, stop = rp[i], rp[i + 1]
        first, finish = offsets[i], offsets[i + 1]
        first_left = lrp[i]
        T = eltype(sources)
        bits = 4 * sizeof(T)
        mask = (one(T) << bits) - one(T)
        for q in (base + lane - 1):team:(stop - 1)
            from = first + starts[q]
            to = q + 1 == stop ? finish : first + starts[q + 1]
            value = zero(eltype(out))
            for pos in from:(to - 1)
                pair = sources[pos]
                l = first_left + typeof(first_left)(pair >>> bits)
                j = lcv[l]
                r = rrp[j] + typeof(j)(pair & mask)
                idx = galerkin_left_index(indices, l)
                value += galerkin_left_value(lv, idx, conjugate) * rv[r]
            end
            out[q] = value
        end
    end
end

function galerkin_product!(
        backend, block, out, rp, nvalues, left, rrp, lv, rv, indices, conjugate, M::GalerkinGatherMap
    )
    nrow = length(rp) - 1
    team = nvalues >= 24 * nrow && block >= 32 ? 32 : 16
    workgroup = (team, min(block, 128) ÷ team)
    galerkin_gather!(backend, workgroup)(
        out, rp, left..., rrp, lv, rv, indices, conjugate, M.offsets, M.starts, M.sources, Int32(team);
        ndrange = (team, nrow)
    )
    return out
end

@inline galerkin_target(::Nothing, rp, cv, i, col, tid) = device_find_column(rp, cv, i, col)
@inline galerkin_target(markers, rp, cv, i, col, tid) = @inbounds markers[col, tid]

@inline function galerkin_direct_row!(
        out, rp, cv, trp, rows, indices, arp, acv, a, prp, pcv, p, i, markers, tid, counts
    )
    @inbounds for q in rp[i]:(rp[i + 1] - 1)
        out[q] = zero(eltype(out))
        isnothing(markers) || (markers[cv[q], tid] = q)
        isnothing(counts) || (counts[q] = zero(eltype(counts)))
    end
    @inbounds for t in trp[i]:(trp[i + 1] - 1)
        r = rows[t]
        left = conj(p[indices[t]])
        for k in arp[r]:(arp[r + 1] - 1)
            j = acv[k]
            left_a = left * a[k]
            for s in prp[j]:(prp[j + 1] - 1)
                q = galerkin_target(markers, rp, cv, i, pcv[s], tid)
                out[q] += left_a * p[s]
                isnothing(counts) || (counts[q] += one(eltype(counts)))
            end
        end
    end
    return nothing
end

@kernel function galerkin_direct_numeric!(
        out, @Const(rp), @Const(cv), @Const(trp), @Const(rows), @Const(indices),
        @Const(arp), @Const(acv), @Const(a), @Const(prp), @Const(pcv), @Const(p)
    )
    i = @index(Global)
    galerkin_direct_row!(out, rp, cv, trp, rows, indices, arp, acv, a, prp, pcv, p, i, nothing, 0, nothing)
end

function galerkin!(C, A, P, Pt, ::Nothing, workspace)
    backend, block = matrix_backend(A), matrix_kernel_block_size(A)
    args = (
        C.nzval, C.rowptr, C.colval, Pt.offsets, Pt.fine_rows, Pt.p_indices,
        A.rowptr, A.colval, A.nzval, P.rowptr, P.colval, P.nzval,
    )
    if backend isa KernelAbstractions.CPU
        markers = galerkin_cpu_markers!(workspace, eltype(C.colval), size(C, 2), size(C, 1))
        with_setup_rows(size(C, 1)) do i, tid
            galerkin_direct_row!(args..., i, markers, tid, nothing)
        end
    else
        galerkin_direct_numeric!(backend, block)(args...; ndrange = size(C, 1))
    end
    return C
end

galerkin!(C, A, P, Pt, G::GalerkinMap, workspace) = galerkin!(C, A, P, G)

function galerkin_values!(workspace, backend, ::Type{T}, n) where {T}
    # Each level consumes A*P before the next level starts. Keep one buffer
    # at its high-water mark and give staged host setup its own backend slot.
    key = backend isa KernelAbstractions.CPU ? :galerkin_host_values : :galerkin_device_values
    buffer = get(workspace.pmis_buffers, key, nothing)
    if isnothing(buffer) || length(buffer) < n
        buffer = reusable_buffer(pmis_buffer(buffer, backend, T, n, nothing))
        workspace.pmis_buffers[key] = buffer
    end
    return buffer
end

function galerkin!(C, A, P, Pt, G::FactorizedGalerkin, workspace)
    backend, block = matrix_backend(A), matrix_kernel_block_size(A)
    values = galerkin_values!(workspace, backend, eltype(A), G.intermediate_nnz)
    galerkin_product!(
        backend, block, values, G.rowptr, G.intermediate_nnz, galerkin_graph(A), P.rowptr,
        A.nzval, P.nzval, nothing, Val(false), G.first
    )
    galerkin_product!(
        backend, block, C.nzval, C.rowptr, nnz(C), galerkin_graph(Pt), G.rowptr,
        P.nzval, values, Pt.p_indices, Val(true), G.second
    )
    return C
end

function galerkin_setup(A, P, Pt, storage, workspace, old, old_coarse, tracker; pmis = false, constant = false)
    if storage == :map
        old = old isa GalerkinMap ? old : nothing
        if pmis
            C, G = pmis_galerkin(A, P, Pt, workspace, old, old_coarse, tracker)
            return C, G, false
        end
        return galerkin_structure(A, P, Pt, old, old_coarse, workspace; constant)
    elseif storage == :none && !pmis
        return galerkin_structure(A, P, Pt, old, old_coarse, workspace; storage, constant)
    end
    backend, block = matrix_backend(A), matrix_kernel_block_size(A)
    ag, pg, tg = galerkin_graph(A), galerkin_graph(P), galerkin_graph(Pt)
    brp, bcv, first_slots, first_terms = galerkin_pair_pattern(backend, block, ag, pg, P.ncol, workspace)
    bg = (brp, bcv)
    rp, cv, second_slots, second_terms = galerkin_pair_pattern(backend, block, tg, bg, P.ncol, workspace)
    same_pattern = !pmis && !isnothing(old_coarse) && size(old_coarse) == (P.ncol, P.ncol) &&
        length(old_coarse.colval) == length(cv) && same_prefix(rp, old_coarse.rowptr, length(rp)) &&
        same_prefix(cv, old_coarse.colval, length(cv))
    C = galerkin_pair_matrix(A, rp, cv, P.ncol, old_coarse, tracker)
    if storage == :none
        galerkin!(C, A, P, Pt, nothing, workspace)
        return C, nothing, same_pattern
    end
    old = old isa FactorizedGalerkin ? old : nothing
    first = galerkin_product_map(
        backend, block, bg, P.ncol, ag, pg, first_slots, first_terms,
        optional_property(old, :first), workspace, tracker
    )
    second = galerkin_product_map(
        backend, block, galerkin_graph(C), P.ncol, tg, bg, second_slots, second_terms,
        optional_property(old, :second), workspace, tracker
    )
    if !isnothing(old)
        brp = copy_reusing(old.rowptr, brp, backend; reallocation_tracker = tracker)
    end
    G = FactorizedGalerkin(brp, length(bcv), first, second)
    galerkin!(C, A, P, Pt, G, workspace)
    return C, G, same_pattern
end

function device_galerkin_reusing(G::FactorizedGalerkin, backend, old; reallocation_tracker = nothing)
    old = old isa FactorizedGalerkin ? old : nothing
    rp = copy_reusing(optional_property(old, :rowptr), G.rowptr, backend; reallocation_tracker)
    first = device_galerkin_reusing(G.first, backend, optional_property(old, :first); reallocation_tracker)
    second = device_galerkin_reusing(G.second, backend, optional_property(old, :second); reallocation_tracker)
    return FactorizedGalerkin(rp, G.intermediate_nnz, first, second)
end

function device_galerkin_reusing(G::GalerkinProductMap, backend, old; reallocation_tracker = nothing)
    offsets = copy_reusing(optional_property(old, :offsets), G.offsets, backend; reallocation_tracker)
    destinations = copy_reusing(optional_property(old, :destinations), G.destinations, backend; reallocation_tracker)
    return GalerkinProductMap(offsets, destinations)
end
