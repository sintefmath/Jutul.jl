using Jutul, Test, SparseArrays, LinearAlgebra

# Records the graph passed to it (see the hypergraph tests)
struct InspectPartitioner <: Jutul.JutulPartitioner end
const INSPECTED_GRAPH = Ref{Any}()
function Jutul.partition(::InspectPartitioner, A, n)
    INSPECTED_GRAPH[] = (A, n)
    return Jutul.partition(LinearPartitioner(), A, n)
end

import Jutul: setup_partitioner_hypergraph, partition_hypergraph
import Jutul: process_partition


@testset "Partitioning" begin
    @test Jutul.compress_partition([1, 3, 6, 5]) == [1, 2, 4, 3]
    @test Jutul.compress_partition(collect(1:10)) == 1:10

    function test_basic_partition_features(p, np)
        for i in 1:np
            @test count(isequal(i), p) > 0
        end
        @test minimum(p) == 1
        @test maximum(p) == np
    end

    m = LinearPartitioner()
    A = sprand(100, 100, 0.2) + I
    A = A + A'

    for np in 1:10
        p = Jutul.partition(LinearPartitioner(), A, np)
        test_basic_partition_features(p, np)
        p = Jutul.partition(MetisPartitioner(), A, np)
        test_basic_partition_features(p, np)
    end

    A_csr = Jutul.StaticSparsityMatrixCSR(copy(A'))
    p = Jutul.partition(MetisPartitioner(), A_csr, 5)
    test_basic_partition_features(p, 5)

    p = Jutul.partition(MetisPartitioner(objective = :vol), A, 5)
    test_basic_partition_features(p, 5)
    @test_throws ArgumentError MetisPartitioner(objective = :foo)
    p = Jutul.partition(MetisPartitioner(:RECURSIVE), A, 5)
    test_basic_partition_features(p, 5)

    l = 1:49
    r = 2:50
    N = vcat(l', r')

    np = 5
    p = Jutul.partition(N, np)
    test_basic_partition_features(p, np)

    function test_partition_groups(p, grps)
        for grp in grps
            pg = p[grp]
            @test all(isequal(first(pg)), pg)
        end
    end

    grps = [[3, 4, 5], [17, 19, 18]]
    p = Jutul.partition(N, np, groups = grps, group_by_weights = false)
    test_partition_groups(p, grps)

    p = Jutul.partition(N, np, groups = grps, group_by_weights = true, buffer_group = true)
    test_partition_groups(p, grps)

    p = Jutul.partition(N, np, groups = grps, group_by_weights = true, buffer_group = false)
    test_partition_groups(p, grps)

    @testset "process_partition" begin
        cart_mesh = CartesianMesh((5, 1))
        umesh = UnstructuredMesh(cart_mesh)
        for g in [cart_mesh, umesh]
            g = CartesianMesh((5,))
            p = [1, 1, 2, 1, 1]
            p_proc = process_partition(g, p)
            @test p_proc == [1, 1, 2, 3, 3] || p_proc == [3, 3, 2, 1, 1]
            p = [1, 1, 2, 3, 3]
            @test process_partition(g, p) == p
            @test !(process_partition(g, p) === p) # Should copy

            p_wgt = process_partition(g, p, weights = [1.0, 1.0, 1.0, 0.0])
            @test p_wgt == [1, 1, 2, 3, 4] || p_wgt == [1, 1, 2, 4, 3]
        end
    end

    @testset "hypergraph" begin
        nn = 3
        ne = 4

        N = [1 2 2 3; 2 3 1 1]

        grps = [[1, 2]]

        G = setup_partitioner_hypergraph(
            N,
            groups = grps,
            num_nodes = nn,
            num_edges = ne
        )
        for g in grps
            p_g = G.partition[first(g)]
            # Weights should be equal to length of group
            @test length(g) == G.node_weights[p_g]
        end
        @test G.node_weights[G.partition[3]] == 1
        @test length(G.edge_weights) == 1
        @test G.edge_weights[1] == 2

        w_n = [5, 7, 13]
        w_e = [1, 5, 3, 7]
        G = setup_partitioner_hypergraph(
            N,
            edge_weights = w_e,
            node_weights = w_n,
            groups = grps,
            num_nodes = nn,
            num_edges = ne
        )
        for g in grps
            p_g = G.partition[first(g)]
            @test sum(w_n[g]) == G.node_weights[p_g]
        end
        @test G.edge_weights[1] == 12

        @test length(partition_hypergraph(G, 2, MetisPartitioner())) == 3
        @test length(partition_hypergraph(G, 2, MetisPartitioner(objective = :vol))) == 3
        @test partition_hypergraph(G, 2, LinearPartitioner()) == [2, 2, 1]
        # The number of parts is used for partitioners other than Metis
        N_line = [1 2 3 4 5 6 7 8 9; 2 3 4 5 6 7 8 9 10]
        @test partition_hypergraph(N_line, 2, LinearPartitioner(), num_nodes = 10) == [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        # The graph passed to non-Metis partitioners is sparse, with the node
        # weights on the diagonal and symmetric edge weights
        w_n = collect(1:10)
        w_e = collect(11:19)
        partition_hypergraph(N_line, 3, InspectPartitioner(), num_nodes = 10, node_weights = w_n, edge_weights = w_e)
        A, n = INSPECTED_GRAPH[]
        @test issparse(A)
        @test n == 3
        @test nnz(A) == 10 + 2 * 9
        @test [A[i, i] for i in 1:10] == w_n
        @test all(f -> A[f, f + 1] == A[f + 1, f] == w_e[f], 1:9)

        if Sys.islinux()
            using KaHyPar
            length(partition_hypergraph(G, 2, KaHyParPartitioner())) == 3
        end
    end
end
