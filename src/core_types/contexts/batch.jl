const SERIAL_BATCHES = ScopedValues.ScopedValue(false)

"""Run `f()` with Jutul's CPU batches serial in this task and its child tasks."""
with_serial_batches(f) = ScopedValues.with(f, SERIAL_BATCHES => true)

"""
    batch_ranges(f, n; minbatch = 1, max_workers = Threads.nthreads())

Call `f(first, last)` on contiguous, inclusive parts of `1:n` and wait for
completion. Use at most `max_workers` and keep at least `minbatch` indices
per worker. A nonempty serial batch runs on the calling task.
"""
@inline function batch_ranges(f::F, n; minbatch = 1, max_workers = Threads.nthreads()) where {F}
    n <= 0 && return nothing
    workers = min(max_workers, n ÷ minbatch)
    if workers <= 1 || SERIAL_BATCHES[]
        f(1, n)
    else
        ThreadTeams.foreach_range(f, n; threads = workers)
    end
    return nothing
end

"""Apply `f(i)` to each index in `indices`, with the worker limits of [`batch_ranges`](@ref)."""
@inline function batch_for(f::F, indices; kwarg...) where {F}
    offset = firstindex(indices) - 1
    batch_ranges(length(indices); kwarg...) do lo, hi
        @inbounds for pos in lo:hi
            f(indices[offset + pos])
        end
    end
    return nothing
end
