# Dense private accumulators in shared memory avoid repeatedly updating the
# global value buffer. Each work item owns one row and its own scratch slots.
@kernel function cuda_galerkin_shared!(
        out, @Const(rp), @Const(lrp), @Const(lcv), @Const(rrp), @Const(lv), @Const(rv),
        @Const(indices), conjugate, @Const(offsets), @Const(destinations), ::Val{B}, ::Val{W}
    ) where {B, W}
    i = @index(Global)
    lane = @index(Local)
    accum = @localmem eltype(out) (B, W)
    @inbounds begin
        base = rp[i]
        width = rp[i + 1] - base
        if width <= W
            for q in 1:width
                accum[lane, q] = zero(eltype(out))
            end
            pos = offsets[i]
            for l in lrp[i]:(lrp[i + 1] - 1)
                j = lcv[l]
                idx = KAPreconditioners.galerkin_left_index(indices, l)
                value = KAPreconditioners.galerkin_left_value(lv, idx, conjugate)
                for r in rrp[j]:(rrp[j + 1] - 1)
                    q = Int32(destinations[pos]) + Int32(1)
                    accum[lane, q] += value * rv[r]
                    pos += one(pos)
                end
            end
            for q in 1:width
                out[base + q - 1] = accum[lane, q]
            end
        else
            KAPreconditioners.galerkin_mapped_row!(
                out, rp, lrp, lcv, rrp, lv, rv, indices, conjugate, offsets, destinations, i
            )
        end
    end
end

function KAPreconditioners.launch_mapped_galerkin!(backend::CUDA.CUDABackend, block, args, nrow, nvalues)
    if eltype(args[1]) <: Union{Float32, Float64} && nrow >= 16_384 && nvalues <= 16 * nrow
        workers = min(block, 128)
        width = nvalues <= 10 * nrow ? Val(16) : Val(24)
        cuda_galerkin_shared!(backend, workers)(args..., Val(workers), width; ndrange = nrow)
    else
        KAPreconditioners.galerkin_mapped_numeric!(backend, block)(args...; ndrange = nrow)
    end
    return nothing
end

# Starts are relative to each output row's contribution range. Each packed
# source encodes an offset in a left row and an offset in its right row.
struct CUDAGalerkinGatherMap{O, P, S}
    offsets::O
    starts::P
    sources::S
end

@kernel function cuda_galerkin_pack!(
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

function KAPreconditioners.galerkin_product_map(
        backend::CUDA.CUDABackend, block, graph, ncol, left, right, slots, terms, old, workspace, tracker
    )
    rp, cv = graph
    nrow, nvalues = length(rp) - 1, length(cv)
    # Wider rows benefit from parallelizing across their output columns.
    # Small products and narrow rows keep the more compact destination map.
    if block >= 16 && nvalues >= 32_768 && nvalues >= 16 * nrow
        width = max(KAPreconditioners.galerkin_max_row_length(left[1]), KAPreconditioners.galerkin_max_row_length(right[1]))
        row_terms = KAPreconditioners.galerkin_max_row_length(slots)
        if width <= 65_536 && row_terms <= typemax(UInt32)
            T = width <= 16 ? UInt8 : width <= 256 ? UInt16 : UInt32
            F = row_terms <= typemax(UInt8) ? UInt8 : row_terms <= typemax(UInt16) ? UInt16 : UInt32
            old_offsets = if old isa Union{CUDAGalerkinGatherMap, KAPreconditioners.GalerkinProductMap}
                old.offsets
            else
                nothing
            end
            old_starts = old isa CUDAGalerkinGatherMap ? old.starts : nothing
            old_sources = old isa CUDAGalerkinGatherMap ? old.sources : nothing
            if old isa KAPreconditioners.GalerkinProductMap
                KAPreconditioners.mark_backend_reallocation!(tracker, KAPreconditioners.backend_buffer_bytes(old.destinations))
            end
            O = KAPreconditioners.galerkin_offset_type(eltype(rp), terms)
            offsets = KAPreconditioners.pmis_offsets(O, slots, backend, block, old_offsets, tracker)
            starts = KAPreconditioners.pmis_buffer(old_starts, backend, F, nvalues, tracker)
            sources = KAPreconditioners.pmis_buffer(old_sources, backend, T, terms, tracker)
            D = KAPreconditioners.galerkin_destination_type(rp)
            destinations = KernelAbstractions.allocate(backend, D, terms)
            KAPreconditioners.galerkin_pair_map_fill!(backend, block)(
                destinations, offsets, rp, cv, left..., right...; ndrange = nrow
            )
            cuda_galerkin_pack!(backend, block)(
                starts, sources, rp, left..., right[1], offsets, destinations; ndrange = nrow
            )
            return CUDAGalerkinGatherMap(offsets, starts, sources)
        end
    end
    if old isa CUDAGalerkinGatherMap
        for buffer in (old.offsets, old.starts, old.sources)
            KAPreconditioners.mark_backend_reallocation!(tracker, KAPreconditioners.backend_buffer_bytes(buffer))
        end
    end
    return KAPreconditioners.galerkin_scatter_map(
        backend, block, graph, ncol, left, right, slots, terms, old, workspace, tracker
    )
end

@kernel function cuda_galerkin_gather!(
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
                idx = KAPreconditioners.galerkin_left_index(indices, l)
                value += KAPreconditioners.galerkin_left_value(lv, idx, conjugate) * rv[r]
            end
            out[q] = value
        end
    end
end

function KAPreconditioners.galerkin_product!(
        backend::CUDA.CUDABackend, block, out, rp, nvalues, left, rrp, lv, rv, indices, conjugate, M::CUDAGalerkinGatherMap
    )
    nrow = length(rp) - 1
    team = nvalues >= 24 * nrow && block >= 32 ? 32 : 16
    workgroup = (team, min(block, 128) ÷ team)
    cuda_galerkin_gather!(backend, workgroup)(
        out, rp, left..., rrp, lv, rv, indices, conjugate, M.offsets, M.starts, M.sources, Int32(team);
        ndrange = (team, nrow)
    )
    return out
end
