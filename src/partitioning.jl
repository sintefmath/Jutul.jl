export LinearPartitioner, MetisPartitioner
struct LinearPartitioner <: JutulPartitioner

end

function partition(::LinearPartitioner, A, m)
    n, l = size(A)
    @assert n == l
    return partition_linear(m, n)
end

function partition_linear(m, n)
    partition = zeros(Int64, n)
    for i in eachindex(partition)
        partition[i] = ceil(i / (n / m))
    end
    return partition
end

function partition_to_lookup(partition::AbstractVector, N = maximum(partition))
    return tuple(map(i -> findall(isequal(i), partition), 1:N)...)
end

function generate_lookup(partitioner, A, n)
    p = partition(partitioner, A, n)
    return partition_to_lookup(p, n)
end

"""
    MetisPartitioner(algorithm = :KWAY; objective = :cut)

Partition with METIS. `objective = :cut` minimizes the (weighted) edge cut,
`:vol` the total communication volume, i.e. the number of ghost cells.
"""
struct MetisPartitioner <: JutulPartitioner
    algorithm::Symbol
    objective::Symbol
    function MetisPartitioner(m = :KWAY; objective = :cut)
        objective in (:cut, :vol) || throw(ArgumentError("objective must be :cut or :vol, was $objective"))
        return new(m, objective)
    end
end

function partition(mp::MetisPartitioner, A::AbstractSparseMatrix, m; kwarg...)
    return partition(mp, generate_metis_graph(A), m; kwarg...)
end

function partition(mp::MetisPartitioner, g, m; alg = mp.algorithm, kwarg...)
    n = g.nvtxs
    if m == 1
        p = ones(Int, n)
    elseif n == m
        p = collect(1:m)
    else
        p = metis_partition(mp, g, m; alg = alg, kwarg...)
    end
    for x in 1:m
        @assert count(isequal(x), p) > 0 "Partitioning of array with $n entries into $m blocks failed: Block $x is empty."
    end
    return p
end

metis_strength(F) = F

function metis_strength(F::AbstractMatrix)
    s = zero(eltype(F))
    n, m = size(F)
    for i in 1:min(n, m)
        s += F[i, i]
    end
    return s
end

function generate_metis_graph(A::SparseMatrixCSC)
    n, m = size(A)
    @assert n == m
    i, j, v = findnz(A)
    V = map(metis_strength, v)
    V = metis_integer_weights(V)
    for i in eachindex(V)
        V[i] = clamp(V[i], 1, typemax(Int32))
    end
    I = vcat(i, j)
    J = vcat(j, i)
    V = vcat(V, V)
    M = sparse(I, J, V, n, n)
    return Metis.graph(M, check = false, weights = true)
end

function metis_integer_weights(x::AbstractVector{<:Integer})
    return x
end

function metis_integer_weights(x::AbstractVector{<:AbstractFloat})
    mv = mean(x) * 0.1
    @. x = Int64(ceil(x / mv))
    return x
end

function generate_metis_graph(A::StaticSparsityMatrixCSR)
    stored_transpose = SparseMatrixCSC(A.n, A.m, A.rowptr, A.colval, A.nzval)
    return generate_metis_graph(stored_transpose)
end

function compress_partition(p::AbstractVector)
    up = sort!(unique(p))
    p_renum = copy(p)
    for i in eachindex(p)
        p_renum[i] = searchsortedfirst(up, p[i])
    end
    return p_renum
end

"""
    p = process_partition(g::JutulMesh, partition; weights = missing)
    p = process_partition(N::Vector{Tuple{Int, Int}}, partition; weights = missing)
    p = process_partition(N::Matrix{Int}, partition; weights = missing)

Perform processing of `partition` on mesh or neighborship to make sure that all
coarse blocks in the partition are connected. Optionally, weights can be passed
that will be used to remove connections with weights that are zero (or within
floating point precision of zero).

The resulting partition vector will be a copy and will have additional coarse
blocks inserted when blocks were split into two or more components.

```julia
g = CartesianMesh((5,))
p = [1, 1, 2, 1, 1] # Block 1 is disconnected!
process_partition(g, p)
```
"""
function process_partition

end

function process_partition(g::JutulMesh, partition; weights = missing)
    return process_partition(get_neighborship(g), partition; weights = weights)
end

function process_partition(neighbors, partition; weights = missing)
    new_p = copy(partition)
    neighbors = Jutul.convert_neighborship(neighbors)
    max_p = maximum(partition)
    for coarse in 1:max_p
        cells = findall(isequal(coarse), partition)
        if length(cells) > 0
            g = Graph(length(cells))
            for (face, n) in enumerate(neighbors)
                if !ismissing(weights) && weights[face] ≈ 0
                    continue
                end
                l, r = n
                p_l = partition[l]
                p_r = partition[r]

                if p_l == p_r == coarse
                    e_start = findfirst(isequal(l), cells)
                    e_end = findfirst(isequal(r), cells)

                    add_edge!(g, e_start, e_end)
                end
            end
            comps = connected_components(g)
            # Note: One component is ok!
            for comp in comps[2:end]
                new_p[cells[comp]] .= max_p + 1
                max_p += 1
            end
        end
    end
    return new_p
end

"""
    cartesian_partition(D::DataDomain, coarse_dims, ptype = :centroids)

Perform Cartesian partition in centroid or IJK space.

# Examples

Generate 5x5x5 partition based on points (suitable for unstructured meshes)

```julia
mesh = CartesianMesh((50, 50, 1))
p_pts = Jutul.cartesian_partition(domain, (5, 5, 5), :centroids)
```

Generate 5x5x5 partition based on IJK indices (suitable for logically Cartesian meshes)

```julia
mesh = CartesianMesh((50, 50, 1))
p_ijk = Jutul.cartesian_partition(domain, (5, 5, 5), :ijk)
```

"""
function cartesian_partition(D::DataDomain, coarse_dims, ptype = :centroids)
    if ptype == :centroids
        pts = D[:cell_centroids]
    elseif ptype == :ijk
        g = physical_representation(D)
        nc = number_of_cells(g)
        ijk = map(i -> cell_ijk(g, i), 1:nc)
        d = dim(g)
        pts = zeros(Int, d, nc)
        for i in 1:nc
            for j in 1:d
                pts[j, i] = ijk[i][j]
            end
        end
    else
        error("Partition type $ptype not supported (must be one of :centroids, :ijk)")
    end
    return cartesian_partition(pts, coarse_dims)
end

function cartesian_partition(pts::AbstractMatrix, dim)
    ndim, npts = size(pts)
    if dim isa Int
        dim = fill(dim, ndim)
    end
    length(dim) == ndim || throw(ArgumentError("Second argument must be one value or one per dimension (=number of rows in pts)"))
    prow = zeros(Int, ndim, npts)
    for d in 1:ndim
        n = dim[d]
        x = view(pts, d, :)
        p_i = view(prow, d, :)
        x0, x1 = extrema(x)
        if x0 ≈ x1
            continue
        end
        dx = (x1 - x0) / n
        for (i, xi) in enumerate(x)
            v = ceil((xi - x0) / dx)
            p_i[i] = clamp(v, 1, n)
        end
    end
    p = zeros(Int, npts)
    for d in 1:ndim
        p_i = view(prow, d, :)
        offset = prod(dim[1:(d - 1)])
        p += p_i .* offset
    end
    p = compress_partition(p)
    minp, maxp = extrema(p)
    @assert minp >= 1
    @assert maxp <= prod(dim)
    return p
end

"""
    partition(N::AbstractMatrix, num_coarse, weights = ones(size(N, 2)); partitioner = MetisPartitioner(), groups = nothing, n = maximum(N), group_by_weights = false, buffer_group = true)

Partition based on neighborship (with optional groups kept contigious after
partitioning)
"""
function partition(
        N::AbstractMatrix, num_coarse, weights = ones(size(N, 2));
        partitioner = MetisPartitioner(),
        groups = nothing,
        n = maximum(N),
        group_by_weights = false,
        buffer_group = false
    )
    @assert size(N, 1) == 2
    @assert size(N, 2) == length(weights)
    weights::AbstractVector
    weights = metis_integer_weights(weights)
    num_coarse::Integer

    has_groups = !isnothing(groups)
    if has_groups && !group_by_weights
        # Some entries are clustered together and should not be divided. We
        # create a subgraph using a partition, and extend back afterwards.
        part = collect(1:n)
        for (i, group) in enumerate(groups)
            for g in group
                part[g] = n + i
            end
        end
        part = compress_partition(part)
        N = part[N]
        n_inner = maximum(part)
    else
        n_inner = n
    end
    if has_groups && group_by_weights
        maxv = 100 * maximum(weights)
        for grp in groups
            for i in axes(N, 2)
                has_left = N[1, i] in grp
                has_right = N[2, i] in grp
                if buffer_group && (has_left || has_right)
                    interior = true
                elseif has_left && has_right
                    interior = true
                else
                    interior = false
                end
                if interior
                    weights[i] = maxv
                end
            end
        end
    end

    @assert num_coarse <= n_inner
    i = vec(N[1, :])
    j = vec(N[2, :])
    I = vcat(i, j)
    J = vcat(j, i)
    V = vcat(weights, weights)
    M = sparse(I, J, V, n_inner, n_inner)

    g = generate_metis_graph(M)
    p = partition(partitioner, g, num_coarse)
    if has_groups && !group_by_weights
        p = p[part]
    end
    return Int64.(p)
end


"""
    load_balanced_endpoint(block_index, nvals, nblocks)

Endpoint for interval `block_index` that subdivides `nvals` into `nblocks` in a
load balanced manner. This is done by adding one element to the first set of
blocks whenever possible.
"""
function load_balanced_endpoint(block_index, nvals, nblocks)
    # @assert nblocks <= nvals
    width = div(nvals, nblocks)
    # Gets added to the nblocks first elements
    remainder = mod(nvals, nblocks)
    # Count number of passed blocks that have an extra element
    passed_wide_blocks = min(block_index, remainder)
    return min(passed_wide_blocks + width * block_index, nvals)
end

"""
    load_balanced_interval(b, n, m)

Create UnitRange for block b ∈ [1, m] for interval of total length n, dividing
each block into a load balanced interval.

# Example
We have the interval 1:10 and want to divide it into 3 blocks. The first block
will have 4 elements, the second will have 3, and the third will have 3.

```julia
julia> Jutul.load_balanced_interval(1, 10, 3)
1:4
julia> Jutul.load_balanced_interval(2, 10, 3)
5:7
julia> Jutul.load_balanced_interval(3, 10, 3)
8:10
"""
function load_balanced_interval(b, n, m)
    start = load_balanced_endpoint(b - 1, n, m) + 1
    stop = load_balanced_endpoint(b, n, m)
    return start:stop
end

"""
    setup_partitioner_hypergraph(N::Matrix{Int};
        num_nodes::Int = maximum(N),
        num_edges::Int = size(N, 2),
        node_weights::Vector{Int} = ones(Int, num_nodes),
        edge_weights::Vector{Int} = ones(Int, num_edges),
        groups = [Int[]]
    )

Set up a hypergraph structure for a given neighborship matrix. `N` should be a
matrix with two rows, with one pair of cells in each column. Optionally node and
edge weights can be provided. If a list of groups are provided, these nodes will
be accumulated together in the hypergraph.
"""
function setup_partitioner_hypergraph(
        N::Matrix{Int};
        num_nodes::Int = maximum(N),
        num_edges::Int = size(N, 2),
        node_weights::Vector{Int} = ones(Int, num_nodes),
        edge_weights::Vector{Int} = ones(Int, num_edges),
        groups = Vector{Vector{Int}}()
    )
    @assert size(N, 1) == 2
    @assert size(N, 2) == num_edges
    @assert length(edge_weights) == num_edges

    compressed_partition = collect(1:num_nodes)
    groups = merge_overlapping_graph_groups(groups)
    touched = [0 for i in 1:num_nodes]
    for (i, group) in enumerate(groups)
        for g in group
            compressed_partition[g] = num_nodes + i
            @assert touched[g] == 0 "$g was already assigned to group $(touched[g]), cannot assign to $i. Programming error?"
            touched[g] = i
        end
    end
    compressed_partition = Jutul.compress_partition(compressed_partition)
    N = compressed_partition[N]
    # Filter connections that are interior in a group
    keep = map(i -> N[1, i] != N[2, i], axes(N, 2))
    edge_indices = (1:num_edges)[keep]
    N = N[:, keep]
    num_nodes_compressed = maximum(compressed_partition)
    node_weights_compressed = zeros(Int, num_nodes_compressed)
    for (i, v) in enumerate(compressed_partition)
        node_weights_compressed[v] += node_weights[i]
    end
    @assert minimum(node_weights_compressed) > 0
    # Create map of all connections
    conn = Dict{Tuple{Int, Int}, Int}()
    for face in axes(N, 2)
        e = edge_indices[face]
        l, r = sort(N[:, face])
        c = (l, r)
        w_f = edge_weights[e]
        if haskey(conn, c)
            conn[c] += w_f
        else
            conn[c] = w_f
        end
    end
    I = Int[]
    J = Int[]
    pos = 1
    conn_pairs = keys(conn)
    num_edges_compressed = length(conn_pairs)
    edge_weights_compressed = zeros(Int, num_edges_compressed)

    N_new = zeros(Int, 2, num_edges_compressed)
    for (i, p) in enumerate(conn_pairs)
        l, r = p
        N_new[1, i] = l
        N_new[2, i] = r
        # I is cell
        push!(I, l)
        push!(I, r)

        # J is connection
        push!(J, i)
        push!(J, i)

        edge_weights_compressed[i] = conn[p]
    end
    V = ones(Int, length(I))
    A = sparse(I, J, V, num_nodes_compressed, num_edges_compressed)
    return (
        graph = A,
        node_weights = node_weights_compressed,
        edge_weights = edge_weights_compressed,
        neighbors = N_new,
        partition = compressed_partition,
        groups = groups,
    )
end

"""
    partition_hypergraph(g, n::Int, partitioner = MetisPartitioner(); expand = true)

Partition a hypergraph from [`setup_partitioner_hypergraph`](@ref) using a given
partitioner. If the optional `expand` parameter is set to true the result will
be expanded to the full graph (i.e. where groups are not condensed).
"""
function partition_hypergraph(g::NamedTuple, n::Int, partitioner = MetisPartitioner(); expand = true)
    p = partition_hypergraph_implementation(g, n, partitioner)
    if expand
        p = p[g.partition]
    end
    return p
end

function partition_hypergraph(N::Matrix{Int}, n::Int, partitioner = MetisPartitioner(); expand = true, output_graph = false, kwarg...)
    g = setup_partitioner_hypergraph(N; kwarg...)
    p = partition_hypergraph(g, n, partitioner, expand = expand)
    return if output_graph
        out = (p, g)
    else
        out = p
    end
end

function partition_hypergraph_implementation(hg, n, partitioner::JutulPartitioner)
    N = hg.neighbors
    num_nodes = size(hg.graph, 1)
    C = sparse(N[1, :], N[2, :], hg.edge_weights, num_nodes, num_nodes)
    C = C + C' + spdiagm(0 => hg.node_weights)
    return partition(partitioner, C, n)
end

function partition_hypergraph_implementation(hg, n, mp::MetisPartitioner)
    g_metis = hypergraph_to_metis_format(hg)
    return metis_partition(mp, g_metis, n)
end

function metis_partition(mp::MetisPartitioner, g, m; alg = mp.algorithm, kwarg...)
    lib = Metis.LibMetis
    objtype = mp.objective == :vol ? lib.METIS_OBJTYPE_VOL : lib.METIS_OBJTYPE_CUT
    options = Metis.Options(objtype = objtype)
    return Metis.partition(g, m; alg = metis_algorithm(alg), options = options, kwarg...)
end

metis_algorithm(alg::Metis.Algorithm.T) = alg

function metis_algorithm(alg::Symbol)
    if alg === :KWAY
        return Metis.Algorithm.KWAY
    elseif alg === :RECURSIVE
        return Metis.Algorithm.RECURSIVE
    else
        throw(ArgumentError("unknown Metis algorithm $(repr(alg)), expected :KWAY or :RECURSIVE"))
    end
end

function hypergraph_to_metis_format(hg)
    N = hg.neighbors
    n = size(hg.graph, 1)
    C = sparse(N[1, :], N[2, :], hg.edge_weights, n, n)
    C = C + C'
    g0 = Metis.graph(C, weights = true)
    w = similar(g0.adjwgt, n)
    @. w = hg.node_weights
    return Metis.Graph(g0.nvtxs, g0.xadj, g0.adjncy, w, g0.adjwgt)
end

function merge_overlapping_graph_groups(groups::Vector{Vector{Int}})
    # Merge groups that contain the same node
    ng = length(groups)
    if ng > 0
        nc = maximum(maximum, groups)
        group_graph = SimpleGraph(nc)
        for group in groups
            for i in group
                for j in group
                    if i != j
                        add_edge!(group_graph, i, j)
                    end
                end
            end
        end
        conn = Graphs.connected_components(group_graph)
        # Filter all trivial groups
        filter!(x -> length(x) > 1, conn)
        groups = conn
    end
    return groups
end
