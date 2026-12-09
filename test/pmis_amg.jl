using Jutul
using Jutul.KAPreconditioners
using LinearAlgebra
using SparseArrays
using Test
import HYPRE

function check_pmis_galerkin(H)
    for l in 1:(length(H.levels) - 1)
        level = H.levels[l]
        A = KAPreconditioners.sparse_matrix(level.A)
        P = level.P
        rp, cv, pv = Array(P.rowptr), Array(P.colval), Array(P.nzval)
        Pt = SparseMatrixCSC(P.ncol, P.nrow, rp, cv, pv)
        coarse = KAPreconditioners.sparse_matrix(H.levels[l + 1].A)
        @test coarse ≈ Pt * A * transpose(Pt)
    end
    return
end

function check_pmis_memory(backend, ::Type{T}, interpolation, coarse_solver) where {T}
    n = 12
    shift = spdiagm(-1 => fill(-one(T), n - 1), 1 => fill(-one(T), n - 1))
    id = sparse(I, n, n)
    Ax, Ay = kron(id, shift), kron(shift, id)
    # Flip the strong direction without changing any stored position.
    A = Ax + T(0.1) * Ay + T(3) * sparse(I, n^2, n^2)
    B = T(0.1) * Ax + Ay + T(3) * sparse(I, n^2, n^2)
    Adev = csr_matrix(A; backend, use_vendor_linalg = false)
    Bdev = csr_matrix(B; backend, use_vendor_linalg = false)
    opts = AMGOptions(; coarsening = PMIS(), interpolation, coarse_solver, coarse_size = 8)
    H = setup_amg(Adev, opts)
    @test length(H.levels) > 1
    check_pmis_galerkin(H)
    level = H.levels[1]
    reference_P = KAPreconditioners.build_prolongation(
        KAPreconditioners.host_csr(Adev), Array(level.cf), Array(level.coarse_map),
        level.P.ncol, Array(level.strength), interpolation
    )
    @test Array(level.P.rowptr) == reference_P.rowptr
    @test Array(level.P.colval) == reference_P.colval
    @test Array(level.P.nzval) ≈ reference_P.nzval
    finest = H.levels[1].A
    @test finest.nzval !== Adev.nzval
    @test H.pattern_rowptr === finest.rowptr
    @test H.pattern_colval === finest.colval
    old_cf = Array(H.levels[1].cf)

    @test resetup_amg!(H, Bdev, :memory) === H
    @test H.levels[1].A === finest
    @test Array(H.levels[1].cf) != old_cf
    @test H.workspace.stage_matrix1 === nothing
    @test H.workspace.stage_matrix2 === nothing
    check_pmis_galerkin(H)

    fresh = setup_amg(Bdev, opts)
    b = KAPreconditioners.backend_copy(backend, T.(1:(n^2)) ./ T(n^2))
    x = similar(b)
    KAPreconditioners.apply!(x, H, b)
    @test Array(x) ≈ Array(fresh * b)
    fill!(x, 0)
    rtol = T == Float32 ? 2.0e-6 : 1.0e-9
    solve!(x, H, b; rtol)
    @test norm(B * Array(x) - Array(b)) ≤ 2rtol * norm(b)

    first_level = H.levels[1]
    first_coarse = H.levels[2].A
    scaled = csr_matrix(T(2) * B; backend, use_vendor_linalg = false)
    @test resetup_amg!(H, scaled, :memory) === H
    @test H.levels[1].P === first_level.P
    @test H.levels[1].galerkin === first_level.galerkin
    @test H.levels[2].A === first_coarse
    @test Array(H * b) ≈ Array(fresh * b) / T(2)
    first_level = H.levels[1]
    @test resetup_amg!(H, Bdev, :partial_sparsity; n_levels_partial_keep = 1) === H
    @test H.levels[1] === first_level
    check_pmis_galerkin(H)

    perm = [2; 1; collect(3:(n^2))]
    changed_graph = csr_matrix(B[perm, perm]; backend)
    @test nnz(changed_graph) == nnz(Bdev)
    @test_throws ArgumentError resetup_amg!(H, changed_graph, :memory)
    return @test Array(H.levels[1].A.nzval) == Array(Bdev.nzval)
end

function check_pmis_relaxation(backend)
    KA = KAPreconditioners
    # HYPRE 3.2.1 CreateSabs(theta=0.5, max_row_sum=0.9), PMIS, and
    # Extended+i give P = [0, 0, 0.5, 1] on this graph.
    A = sparse([0.0 -1 0 0; -0.1 2 0 0; 0 0 2 -1; 0 0 -1 2])
    basis = [KA.backend_copy(backend, collect(e)) for e in eachcol(Matrix(1.0I, 4, 4))]
    for interpolation in (ExtendedIInterpolation(), ClassicalInterpolation()), storage in (:map, :factorized, :none)
        opts = AMGOptions(; coarsening = PMIS(), coarse_size = 2, interpolation, galerkin_storage = storage)
        C = csr_matrix(A; backend)
        H = setup_amg(C, opts)
        @test diff(Array(H.levels[1].P.rowptr))[1:2] == [0, 0]
        @test Array(H.levels[1].P.nzval) ≈ [0.5, 1]
        for reuse in (:memory, :sparsity)
            resetup_amg!(H, C, reuse)
            M = hcat([Array(H * e) for e in basis]...)
            @test rank(M) == 4
        end
    end

    # With signed strength every row of this SPD matrix is weakened.
    # BoomerAMG with relaxation type 18 falls back to one sweep: x = b/73.
    n = 64
    Id = Matrix(1.0I, n, n)
    A = sparse(ones(n, n) + 9Id - 2reverse(Id; dims = 1))
    b = KA.backend_copy(backend, ones(n))
    H = setup_amg(csr_matrix(A; backend), AMGOptions(coarsening = PMIS()))
    @test length(H.levels) == 1
    @test Array(H * b) ≈ ones(n) / 73
    if backend isa KA.KernelAbstractions.CPU
        HYPRE.Init()
        reference = HYPRE.BoomerAMG(
            CoarsenType = 8, InterpType = 6, StrongThreshold = 0.5, MaxRowSum = 0.9,
            MaxCoarseSize = 50, RelaxType = 18, CycleRelaxType = (9, 3), RelaxOrder = 0,
            MaxIter = 1, Tol = 0.0, PrintLevel = 0
        )
        x = HYPRE.solve(reference, HYPRE.HYPREMatrix(A), HYPRE.HYPREVector(b))
        @test H * b ≈ copy!(zeros(n), x)
    end
    for reuse in (:operators, :memory)
        resetup_amg!(H, csr_matrix(-2A; backend), reuse)
        @test Array(H * b) ≈ -ones(n) / 146
    end
    # Explicit SPAI0 still uses the requested sweep count.
    for steps in (1, 2)
        opts = AMGOptions(coarsening = PMIS(), coarse_solver = :spai0, coarse_steps = steps)
        H = setup_amg(csr_matrix(A; backend), opts)
        d = 10 / 163
        @test Array(H * b) ≈ fill(steps == 1 ? d : d * (2 - 71d), n)
    end
    return
end

function check_absolute_row_sum(backend)
    # HYPRE's double-precision CreateSabs drops the first two edges and
    # retains the third for these Float32 inputs and thresholds.
    for (d, a, m, expected) in (
            (3.2f38, 2.5f37, 0.9f0, false),
            (1.0f0, 1.0f-10, prevfloat(1.0f0), false),
            (1.0f0, 0.2f0, 0.9f0, true),
        )
        C = csr_matrix(sparse([d a; a d]); backend)
        for mode in (:absolute, :signed_fallback)
            strong = Array(KAPreconditioners.strength(C, 0.5, m; strength_type = mode))
            @test strong == [false, expected, expected, false]
        end
    end
    return
end

function check_pmis_rerank(backend)
    n = 64
    lo, hi = fill(-0.75, n - 1), fill(-1.0, n - 1)
    diagonal = fill(3.0, n)
    A = csr_matrix(spdiagm(-1 => lo, 0 => diagonal, 1 => hi); backend)
    B = csr_matrix(spdiagm(-1 => hi, 0 => diagonal, 1 => lo); backend)
    opts = AMGOptions(
        coarsening = PMIS(), interpolation = ClassicalInterpolation(0.0, 1),
        coarse_solver = :spai0, coarse_size = 4
    )
    H = setup_amg(A, opts)
    old = H.levels[1]
    initial_strength = Array(old.strength)
    initial_split = Array(old.cf)
    initial_cols = Array(old.P.colval)
    resetup_amg!(H, B, :memory)
    current = H.levels[1]
    @test Array(current.strength) == initial_strength
    @test Array(current.cf) == initial_split
    @test Array(current.P.colval) != initial_cols
    return check_pmis_galerkin(H)
end

function check_galerkin_storage(backend, coarsening)
    n = 12
    shift = spdiagm(-1 => fill(-0.8, n - 1), 1 => fill(-1.0, n - 1))
    id = sparse(I, n, n)
    Ax, Ay = kron(id, shift), kron(shift, id)
    D = 4 * sparse(I, n^2, n^2)
    A = csr_matrix(Ax + 0.25Ay + D; backend, use_vendor_linalg = false)
    B = csr_matrix(0.25Ax + Ay + D; backend, use_vendor_linalg = false)
    for storage in (:map, :factorized, :none)
        @testset "$storage" begin
            options = AMGOptions(; coarsening, galerkin_storage = storage, coarse_solver = :spai0, coarse_size = 8)
            H = setup_amg(A, options)
            @test length(H.levels) > 1
            G = H.levels[1].galerkin
            if storage == :none
                @test all(level -> isnothing(level.galerkin), H.levels)
                for reuse in (:operators, :partial_operators, :partial_sparsity, :none)
                    @test_throws ArgumentError resetup_amg!(H, B, reuse)
                end
                @test Array(H.levels[1].A.nzval) == Array(A.nzval)
            elseif storage == :factorized
                @test G isa KAPreconditioners.FactorizedGalerkin
            elseif storage == :map && coarsening isa Aggregation
                @test G.p_left === G.p_right === nothing
            end
            if storage == :factorized && coarsening isa PMIS
                buffers = H.workspace.pmis_buffers
                key = if backend isa KAPreconditioners.KernelAbstractions.CPU
                    :galerkin_host_values
                else
                    :galerkin_device_values
                end
                required = maximum(level -> level.galerkin.intermediate_nnz, H.levels[1:(end - 1)])
                @test length(buffers[key]) >= required
                values = buffers[key]
                resetup_amg!(H, A, :operators)
                @test buffers[key] === values
            end
            check_pmis_galerkin(H)
            modes = if storage == :none
                (:sparsity, :memory)
            else
                (:operators, :sparsity, :memory, :partial_operators, :partial_sparsity)
            end
            for (i, reuse) in enumerate(modes)
                update = if isodd(i)
                    B
                else
                    A
                end
                @test resetup_amg!(H, update, reuse; n_levels_partial_keep = 1) === H
                check_pmis_galerkin(H)
            end
            if storage != :map && coarsening isa PMIS
                @test !haskey(H.workspace.pmis_buffers, :galerkin_entries)
            end
            if storage == :none
                @test_throws ArgumentError resetup_amg!(H, Ax + Ay + D)
                @test all(level -> isnothing(level.galerkin), H.levels)
            end
        end
    end
    return nothing
end

function check_galerkin_gather(backend)
    KA = KAPreconditioners
    for (ncol, index_type) in ((16, UInt8), (128, UInt16))
        nrow = 32_768 ÷ ncol
        A = spdiagm(0 => fill(2.0, nrow), 1 => fill(-0.5, nrow - 1))
        B = sparse([1.0 + (i + j) % 23 for i in 1:nrow, j in 1:ncol])
        a, b = map(M -> csr_matrix(M; backend), (A, B))
        left, right = KA.galerkin_graph(a), KA.galerkin_graph(b)
        workspace = KA.SetupWorkspace(Float64, eltype(a.colval))
        block = 128
        rp, cv, slots, terms = KA.galerkin_pair_pattern(backend, block, left, right, ncol, workspace)
        C = KA.galerkin_pair_matrix(a, rp, cv, ncol, nothing, nothing)
        graph = KA.galerkin_graph(C)
        M = KA.galerkin_product_map(backend, block, graph, ncol, left, right, slots, terms, nothing, workspace, nothing)
        expected = A * B
        if backend isa KA.KernelAbstractions.CPU
            # Exercise the workgroup kernels through KA on a non-CUDA backend.
            KA.galerkin_shared!(backend, block)(
                C.nzval, C.rowptr, left..., b.rowptr, a.nzval, b.nzval, nothing, Val(false),
                M.offsets, M.destinations, Val(block), Val(16); ndrange = nrow
            )
            @test KA.sparse_matrix(C) ≈ expected
            starts = similar(C.colval, index_type, nnz(C))
            sources = similar(C.colval, index_type, terms)
            KA.galerkin_pack_gather!(backend, block)(
                starts, sources, C.rowptr, left..., b.rowptr, M.offsets, M.destinations; ndrange = nrow
            )
            M = KA.GalerkinGatherMap(M.offsets, starts, sources)
        end
        @test eltype(M.sources) === index_type
        @test eltype(M.starts) === index_type
        KA.galerkin_product!(
            backend, block, C.nzval, C.rowptr, nnz(C), left, b.rowptr,
            a.nzval, b.nzval, nothing, Val(false), M
        )
        @test KA.sparse_matrix(C) ≈ expected
    end
    return nothing
end

function check_spai0_zero_sweep(backend)
    K = KAPreconditioners
    n = 259
    rows = repeat(2:n; inner = 12)
    cols = repeat(1:12, n - 1)
    host = sparse(rows, cols, fill(8.0, length(rows)), n, n)
    host[1, 1] = 1.0e-308
    b = zeros(n)
    b[1] = 1.0e-308
    A = K.csr_matrix(host; backend, index_type = Int64, use_vendor_linalg = false)
    state = K.setup_smoother(A, K.SPAI0())
    rhs = K.backend_copy(backend, b)
    x, residual = similar(rhs), similar(rhs)
    K.zero_smooth_residual!(x, residual, A, rhs, state)
    correction = Array(x)
    @test correction[1] ≈ 1
    @test Array(residual) ≈ b - host * correction
    return nothing
end

@testset "SPAI0 zero sweep on CPU" begin
    check_spai0_zero_sweep(KAPreconditioners.KernelAbstractions.CPU())
end

@testset "Galerkin storage on KA CPU" begin
    @test_throws ArgumentError AMGOptions(galerkin_storage = :invalid)
    @test_throws ArgumentError AMGOptions(galerkin_storage = :sparsity)
    @test_throws ArgumentError AMGOptions(galerkin_storage = :auto)
    @test KAPreconditioners.galerkin_destination_type(Int32[1, 257]) == UInt8
    @test KAPreconditioners.galerkin_destination_type(Int32[1, 258]) == UInt16
    @test KAPreconditioners.galerkin_destination_type(Int32[1, 65_538]) == Int32
    @test KAPreconditioners.galerkin_offset_type(Int32, typemax(Int32)) == Int
    backend = KAPreconditioners.KernelAbstractions.CPU()
    check_galerkin_gather(backend)
    check_galerkin_storage(backend, HMIS())
    check_galerkin_storage(backend, PMIS())
    check_galerkin_storage(backend, Aggregation())
end

@testset "PMIS symbolic AMG setup on KA CPU" begin
    backend = KAPreconditioners.KernelAbstractions.CPU()
    check_pmis_relaxation(backend)
    check_absolute_row_sum(backend)
    check_pmis_memory(backend, Float64, ExtendedIInterpolation(0.1, 2, 2), :lu)
    check_pmis_memory(backend, Float32, ClassicalInterpolation(), :spai0)
    check_pmis_rerank(backend)

    # Directed strength with an isolated row exercises split repair and
    # empty interpolation rows. CSC input also exercises reset dispatch.
    A = sparse([4.0 -1 0 0; 0 4 -1 0; 0 0 4 0; 0 0 0 4])
    H = setup_amg(A, AMGOptions(coarsening = PMIS(), coarse_size = 1))
    @test H.levels[1].cf[4] == -3
    check_pmis_galerkin(H)
    @test resetup_amg!(H, 2A, :memory) === H
    @test H * ones(4) ≈ setup_amg(2A, H.options) * ones(4)
end

if Base.find_package("CUDA") !== nothing
    import CUDA
    if CUDA.functional()
        @testset "SPAI0 subgroup sweeps on CUDA" begin
            CUDA.allowscalar(false)
            K = KAPreconditioners
            backend = CUDA.CUDABackend()
            for (n, band, T, I, block_size, lanes, workgroup, split) in (
                    (259, 2, Float64, Int32, 128, 1, 32, false),
                    (259, 7, Float32, Int32, 50, 8, 48, false),
                    (259, 7, Float64, Int64, 128, 8, 128, false),
                    (2305, 6, Float32, Int16, 128, 16, 128, false),
                    (2305, 256, Float64, Int64, 128, 8, 128, true),
                )
                rows, cols, values = Int[], Int[], T[]
                # Leave the first row empty and make the launch tail partial.
                for i in 2:n, j in max(1, i - band):min(n, i + band)
                    push!(rows, i)
                    push!(cols, j)
                    push!(values, i == j ? T(2) : -inv(T(2band + 1)))
                end
                host = sparse(rows, cols, values, n, n)
                A = K.csr_matrix(host; backend, index_type = I, block_size, use_vendor_linalg = false)
                state = K.setup_smoother(A, K.SPAI0())
                @test (state.sweep.lanes, state.sweep.workgroup, state.sweep.split_zero) == (lanes, workgroup, split)
                b = collect(range(T(1), T(2); length = n))
                src = sin.(b)
                bg, sg = CUDA.CuArray(b), CUDA.CuArray(src)
                x, residual = similar(bg), similar(bg)
                K.zero_smooth_residual!(x, residual, A, bg, state)
                diagonal = Array(state.diagonal)
                x_ref = diagonal .* b
                @test Array(x) ≈ x_ref
                @test Array(residual) ≈ b - host * x_ref
                K.smooth_once_to!(x, sg, A, bg, state)
                first_step = src + diagonal .* (b - host * src)
                @test Array(x) ≈ first_step
                second_step = first_step + diagonal .* (b - host * first_step)
                @test Array(K.smooth_result!(copy(sg), A, bg, state, 2)) ≈ second_step
            end
        end
        @testset "SPAI0 zero sweep on CUDA" begin
            check_spai0_zero_sweep(CUDA.CUDABackend())
        end
        @testset "PMIS symbolic AMG setup on CUDA" begin
            CUDA.allowscalar(false)
            backend = CUDA.CUDABackend()
            check_pmis_relaxation(backend)
            check_absolute_row_sum(backend)
            check_pmis_memory(backend, Float32, ExtendedIInterpolation(0.1, 2, 2), :spai0)
            check_pmis_memory(backend, Float64, ExtendedIInterpolation(), :lu)
            check_pmis_rerank(backend)
        end
        @testset "Galerkin storage on CUDA" begin
            backend = CUDA.CUDABackend()
            check_galerkin_gather(backend)
            check_galerkin_storage(backend, PMIS())
            check_galerkin_storage(backend, HMIS())
            check_galerkin_storage(backend, Aggregation())
        end
    end
end
