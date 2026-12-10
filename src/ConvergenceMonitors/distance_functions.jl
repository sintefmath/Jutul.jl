"""
    δ, names = compute_distance(report; distance_function = v -> max.(v, 1.0), pools = nothing, pooling_norm = Inf, pooling_args = NamedTuple())

Compute the distance from convergence for a nonlinear iteration report (the
`:errors` entry of a step report). The residual measures in the report, scaled
by their tolerances, are flattened into a vector and passed to
`distance_function`. A distance of one means that the corresponding measure has
converged. The distance function must return values of at least one, otherwise
an `ArgumentError` is thrown (see `check_distances`).

If `pools` is given, the distances are pooled into one distance per pool using
the `pooling_norm`-norm of the excess distance (see `pool_distances`). Pools can
be given as a vector of index vectors, a vector of strings or regexes matched
against the measure names, or `:all` to pool all measures into one. Note that
`:all` selects the measures to pool, not how they are combined: with the
default `pooling_norm = Inf` and distance function, `pools = :all` gives a
single distance equal to the maximum distance over all measures, while other
norms give other combinations. Additional keyword arguments to
`pool_distances` can be passed through `pooling_args`.

Returns the distances and the names of the residual measures or pools.
"""
function compute_distance(
        report;
        distance_function = v -> max.(v, 1.0),
        pools = nothing,
        pooling_norm = Inf,
        pooling_args = NamedTuple(),
    )

    # Compute scaled residual measures
    measures = residual_measures(report)
    m, names = flatten_dict(measures)
    δ = distance_function(m)
    check_distances(δ)
    if !isnothing(pools)
        @assert length(δ) == length(m) "Pooling is only supported if number of distances equals number of residual measures"
        δ, names = pool_distances(δ, names, pools, pooling_norm; pooling_args...)
    end
    δ = δ isa Number ? [δ] : δ

    return δ, names

end

"""
    check_distances(δ)

Check that the distances from convergence are at least one, which the
convergence monitor relies on: one means converged, and the contraction
factor analysis takes logarithms of the distances. Throws an `ArgumentError`
otherwise. Non-finite distances (from non-finite residuals) are not rejected,
since these are handled as a failure by the simulator.
"""
function check_distances(δ)

    if any(<(1), δ)
        δ_min = minimum(d for d in δ if d < 1)
        throw(ArgumentError("Distances from convergence must be at least one (one means converged), got $δ_min. Check the distance function, e.g., use the default v -> max.(v, 1.0)."))
    end
    return nothing

end

"""
    δ_pooled, pool_names = pool_distances(d, names, pools, p = Inf; check_coverage = true, pool_names = nothing)

Pool the distances `d` into one distance per pool. The pooled distance is
`norm(max.(d[pool] .- 1, 0), p) + 1`, so that a pool has converged (distance
one) if and only if all its members have converged. Pools can be given as a
vector of index vectors, a vector of strings or regexes matched against `names`
(using the keyword argument `search_fn`, defaulting to `contains`), or `:all`
for a single pool named `AllMeasures`. With p = Inf and distances of at least
one (as with the default distance function), the pooled distance is the
maximum distance in the pool.
If `check_coverage` is true, the pools must cover all measures. The pools are
named by `pool_names` if given, otherwise by the names of their members.
"""
function pool_distances(d, names::Vector{String}, pools::Vector{Vector{Int64}}, p = Inf; check_coverage = true, pool_names = nothing)

    if check_coverage
        pix = unique(vcat(pools...))
        @assert all(in(pix), 1:length(d)) "Pools do not cover all residual measures"
    end
    m_pooled = Vector{Float64}(undef, length(pools))
    pools_str = Vector{Vector{String}}(undef, length(pools))
    for (k, pool) in enumerate(pools)
        @views m_pooled[k] = norm(max.(d[pool] .- 1, 0.0), p) + 1
        pools_str[k] = names[pool]
    end

    if pool_names !== nothing
        @assert length(pool_names) == length(pools) "Number of pool names must match number of pools"
        pools_str = pool_names
    end

    return m_pooled, pools_str

end

function pool_distances(
        d, names::Vector{String}, pools::Union{Vector{String}, Vector{Regex}}, args...;
        search_fn = contains, kwargs...
    )

    pools_int = Vector{Vector{Int64}}(undef, length(pools))
    for (k, pool) in enumerate(pools)
        ix = findall(search_fn.(names, pool))
        @assert !isempty(ix) "No residual measures found for pool: $pool"
        pools_int[k] = ix
    end

    return pool_distances(d, names, pools_int, args...; kwargs...)

end

function pool_distances(d, names::Vector{String}, pools::Symbol, args...; kwargs...)

    pools == :all || error("This version only supports :all, got: $pools")
    pools_int = [collect(1:length(names))]
    pool_names = ["AllMeasures"]
    return pool_distances(d, names, pools_int, args...; pool_names = pool_names, kwargs...)

end
