# Factorized Galerkin setup applies the same CSR product to B = A*P and C = P'*B.
# Symbolic setup needs only the row pointers and column indices of each operand.
# During numeric updates, Pt.p_indices points into the current P values.
galerkin_graph(A::Union{StaticSparsityMatrixCSR, Prolongation}) = (A.rowptr, A.colval)
galerkin_graph(Pt::TransposeMap) = (Pt.offsets, Pt.fine_rows)

# Count one term for each pair of entries that contributes to the product row.
# The scan of these counts gives each row a slice for all of its terms.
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
        first = slots[i]
        pos = first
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
    # Markers are indexed by column and by the thread ID from with_setup_rows.
    workers = if parallel_setup_rows(nrows)
        Threads.maxthreadid()
    else
        1
    end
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

# Both methods build the output CSR pattern and return a separate set of row
# offsets (`slots`) for the uncombined terms. A row can have many terms for
# each of its output columns.
function galerkin_pair_pattern(::KernelAbstractions.CPU, block, left, right, ncol, workspace)
    lrp, lcv = left
    rrp, rcv = right
    nrow, Ti = length(lrp) - 1, eltype(rcv)
    markers = galerkin_cpu_markers!(workspace, Ti, ncol, nrow)
    counts = resize!(workspace.int2, nrow)
    slots = Vector{Int}(undef, nrow + 1)
    slots[1] = 1
    # First visit each row to size the CSR arrays. The second pass writes sorted
    # unique columns using scratch owned by the thread processing that row.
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
    # Each work item sorts and deduplicates its slice of candidate columns.
    # Scan the resulting unique counts to lay out the final CSR rows.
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
    # Destinations are zero-based within the output row. A 256-entry row
    # has destinations 0 through 255.
    if width <= 256
        return UInt8
    elseif width <= 65_536
        return UInt16
    else
        return eltype(rp)
    end
end

function galerkin_offset_type(::Type{Ti}, terms) where {Ti}
    # The final row pointer is terms + 1 and must fit as well.
    if terms < typemax(Ti)
        return Ti
    end
    return Int
end

function galerkin_gather_types(block, nrow, nvalues, left, right, slots)
    # Wider rows give a group of work items enough output columns to gather
    # independently. Small or narrow products use one work item per row.
    block >= 16 && nvalues >= max(32_768, 16 * nrow) || return nothing
    width = max(galerkin_max_row_length(left[1]), galerkin_max_row_length(right[1]))
    row_terms = galerkin_max_row_length(slots)
    width <= 65_536 && row_terms <= typemax(UInt32) || return nothing

    # A source pair splits its bits evenly between the two zero-based input
    # offsets. The start type also has to hold the end cursor of the row.
    SourcePair = if width <= 16
        UInt8
    elseif width <= 256
        UInt16
    else
        UInt32
    end
    StartIndex = if row_terms <= typemax(UInt8)
        UInt8
    elseif row_terms <= typemax(UInt16)
        UInt16
    else
        UInt32
    end
    return StartIndex, SourcePair
end

# Convert a row's scatter destinations into source pairs grouped by output
# column. Reuse starts as counts, then as write cursors, while packing.
@kernel function galerkin_pack_gather!(
        starts, sources, @Const(rp), @Const(lrp), @Const(lcv), @Const(rrp),
        @Const(offsets), @Const(destinations)
    )
    i = @index(Global)
    @inbounds begin
        base, stop = rp[i], rp[i + 1]
        first = offsets[i]
        StartIndex, SourcePair = eltype(starts), eltype(sources)
        offset_bits = 4 * sizeof(SourcePair)
        for q in base:(stop - 1)
            starts[q] = zero(StartIndex)
        end
        for pos in first:(offsets[i + 1] - 1)
            q = base + destinations[pos]
            starts[q] += one(StartIndex)
        end
        prefix = zero(StartIndex)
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
            left_offset = SourcePair(l - first_left) << offset_bits
            for r in first_right:(rrp[j + 1] - 1)
                q = base + destinations[pos]
                sources[first + starts[q]] = left_offset | SourcePair(r - first_right)
                starts[q] += one(StartIndex)
                pos += one(pos)
            end
        end
        # Each cursor now points just past its column's terms. Shift right to
        # restore the starts, and set the first column's relative start to zero.
        for q in (stop - 1):-1:(base + 1)
            starts[q] = starts[q - 1]
        end
        if base < stop
            starts[base] = zero(StartIndex)
        end
    end
end

function galerkin_product_map(backend, block, graph, ncol, left, right, slots, terms, old, workspace, tracker)
    rp, cv = graph
    nrow, nvalues = length(rp) - 1, length(cv)
    host = backend isa KernelAbstractions.CPU
    packed_types = nothing
    if !host
        packed_types = galerkin_gather_types(block, nrow, nvalues, left, right, slots)
    end
    OffsetIndex = galerkin_offset_type(eltype(rp), terms)
    offsets = pmis_offsets(OffsetIndex, slots, backend, block, optional_property(old, :offsets), tracker)

    # Both formats start with a destination for each term in CSR traversal order.
    # Only a scatter map retains that array after setup.
    old_destinations = nothing
    if isnothing(packed_types) && old isa GalerkinProductMap
        old_destinations = old.destinations
    end
    DestinationIndex = galerkin_destination_type(rp)
    destinations = pmis_buffer(old_destinations, backend, DestinationIndex, terms, tracker)
    args = (destinations, offsets, rp, cv, left..., right...)
    if host
        markers = galerkin_cpu_markers!(workspace, eltype(rp), ncol, nrow)
        with_setup_rows(nrow) do i, tid
            galerkin_map_row!(args..., i, markers, tid)
        end
    else
        galerkin_pair_map_fill!(backend, block)(args...; ndrange = nrow)
    end
    # The row offsets can be reused across formats. Account for the old
    # format's other buffers when a changed product selects a different format.
    if isnothing(packed_types)
        if old isa GalerkinGatherMap
            mark_backend_reallocation!(tracker, backend_buffer_bytes(old.starts) + backend_buffer_bytes(old.sources))
        end
        return GalerkinProductMap(offsets, destinations)
    end

    old_gather = nothing
    if old isa GalerkinGatherMap
        old_gather = old
    elseif old isa GalerkinProductMap
        mark_backend_reallocation!(tracker, backend_buffer_bytes(old.destinations))
    end
    StartIndex, SourcePair = packed_types
    starts = pmis_buffer(optional_property(old_gather, :starts), backend, StartIndex, nvalues, tracker)
    sources = pmis_buffer(optional_property(old_gather, :sources), backend, SourcePair, terms, tracker)
    galerkin_pack_gather!(backend, block)(
        starts, sources, rp, left..., right[1], offsets, destinations; ndrange = nrow
    )
    return GalerkinGatherMap(offsets, starts, sources)
end

@inline function galerkin_accumulate_mapped!(
        out, base, stride, lrp, lcv, rrp, lv, rv, indices, conjugate, offsets, destinations, i
    )
    pos = @inbounds offsets[i]
    # Match the traversal that built destinations. Global output is contiguous.
    # Workgroup scratch interleaves the rows of the work items in the group.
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

# Each work item owns a row and updates private slots in workgroup memory,
# then writes the row to global memory once. Rows wider than the scratch
# capacity use the global accumulation path directly.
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
        # Numeric product rows can contain substantial work even on coarse
        # grids. Use the numeric batching threshold rather than the symbolic
        # setup's 4096-row cutoff, retaining the same maps and workspace.
        foreach_cpu_row(nrow, 128) do i
            galerkin_mapped_row!(args..., i)
        end
    elseif eltype(out) <: Union{Float32, Float64} && nrow >= 16_384 && nvalues <= 16 * nrow
        # Size the scratch from the mean row width. The kernel checks each
        # actual row width before using its share of the scratch.
        width = if nvalues <= 10 * nrow
            16
        else
            32
        end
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
        row_term_start = offsets[i]
        row_term_stop = offsets[i + 1]
        first_left = lrp[i]
        SourcePair = eltype(sources)
        offset_bits = 4 * sizeof(SourcePair)
        right_mask = (one(SourcePair) << offset_bits) - one(SourcePair)
        for q in (base + lane - 1):team:(stop - 1)
            term_start = row_term_start + starts[q]
            # The last output column ends at the row's sentinel offset.
            term_stop = if q + 1 == stop
                row_term_stop
            else
                row_term_start + starts[q + 1]
            end
            value = zero(eltype(out))
            for pos in term_start:(term_stop - 1)
                pair = sources[pos]
                l = first_left + typeof(first_left)(pair >>> offset_bits)
                j = lcv[l]
                r = rrp[j] + typeof(j)(pair & right_mask)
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
    # The first launch dimension distributes columns within a row. These team
    # sizes control scheduling, and every work item accumulates independently.
    team = if nvalues >= 24 * nrow && block >= 32
        32
    else
        16
    end
    workgroup = (team, min(block, 128) ÷ team)
    galerkin_gather!(backend, workgroup)(
        out, rp, left..., rrp, lv, rv, indices, conjugate, M.offsets, M.starts, M.sources, Int32(team);
        ndrange = (team, nrow)
    )
    return out
end

@inline galerkin_target(::Nothing, rp, cv, i, col, tid) = device_find_column(rp, cv, i, col)
@inline galerkin_target(markers, rp, cv, i, col, tid) = @inbounds markers[col, tid]

# Multiply P'*A*P directly over the known coarse pattern. Host map setup also
# passes counts to size the lists of contributing triples for each entry.
@inline function galerkin_direct_row!(
        out, rp, cv, trp, rows, indices, arp, acv, a, prp, pcv, p, i, markers, tid, counts
    )
    @inbounds for q in rp[i]:(rp[i + 1] - 1)
        out[q] = zero(eltype(out))
        if !isnothing(markers)
            markers[cv[q], tid] = q
        end
        if !isnothing(counts)
            counts[q] = zero(eltype(counts))
        end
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
                if !isnothing(counts)
                    counts[q] += one(eltype(counts))
                end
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
    key = if backend isa KernelAbstractions.CPU
        :galerkin_host_values
    else
        :galerkin_device_values
    end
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
        if !(old isa GalerkinMap)
            old = nothing
        end
        if pmis
            C, G = pmis_galerkin(A, P, Pt, workspace, old, old_coarse, tracker)
            return C, G, false
        end
        return galerkin_structure(A, P, Pt, old, old_coarse, workspace; constant)
    elseif storage == :none && !pmis
        return galerkin_structure(A, P, Pt, old, old_coarse, workspace; storage, constant)
    end
    backend, block = matrix_backend(A), matrix_kernel_block_size(A)
    a_graph = galerkin_graph(A)
    p_graph = galerkin_graph(P)
    pt_graph = galerkin_graph(Pt)
    intermediate_rp, intermediate_cv, first_slots, first_terms = galerkin_pair_pattern(
        backend, block, a_graph, p_graph, P.ncol, workspace
    )
    intermediate_graph = (intermediate_rp, intermediate_cv)
    rp, cv, second_slots, second_terms = galerkin_pair_pattern(
        backend, block, pt_graph, intermediate_graph, P.ncol, workspace
    )
    # CPU hierarchy setup uses this flag to carry its CSR pattern forward.
    # Compare against the old pattern before copying into its buffers.
    same_pattern = !pmis && !isnothing(old_coarse) && size(old_coarse) == (P.ncol, P.ncol) &&
        length(old_coarse.colval) == length(cv) && same_prefix(rp, old_coarse.rowptr, length(rp)) &&
        same_prefix(cv, old_coarse.colval, length(cv))
    C = galerkin_pair_matrix(A, rp, cv, P.ncol, old_coarse, tracker)
    if storage == :none
        # PMIS uses the two products to discover the pattern on the matrix
        # backend. Numeric updates use the resulting coarse CSR directly.
        galerkin!(C, A, P, Pt, nothing, workspace)
        return C, nothing, same_pattern
    end
    if !(old isa FactorizedGalerkin)
        old = nothing
    end
    first = galerkin_product_map(
        backend, block, intermediate_graph, P.ncol, a_graph, p_graph, first_slots, first_terms,
        optional_property(old, :first), workspace, tracker
    )
    second = galerkin_product_map(
        backend, block, galerkin_graph(C), P.ncol, pt_graph, intermediate_graph, second_slots, second_terms,
        optional_property(old, :second), workspace, tracker
    )
    if !isnothing(old)
        intermediate_rp = copy_reusing(old.rowptr, intermediate_rp, backend; reallocation_tracker = tracker)
    end
    # The maps encode all numeric destinations and sources. The intermediate
    # row pointers still delimit the rows of A*P for the second product.
    G = FactorizedGalerkin(intermediate_rp, length(intermediate_cv), first, second)
    galerkin!(C, A, P, Pt, G, workspace)
    return C, G, same_pattern
end

function device_galerkin_reusing(G::FactorizedGalerkin, backend, old; reallocation_tracker = nothing)
    # Staged setup builds scatter maps on the host before transferring them.
    if !(old isa FactorizedGalerkin)
        old = nothing
    end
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
