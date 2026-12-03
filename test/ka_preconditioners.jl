using Jutul
using Jutul.KAPreconditioners
using KernelAbstractions
import Jutul.Krylov: gmres
using LinearAlgebra
using SparseArrays
using Jutul.StaticArrays: SMatrix, SVector
using Test

@testset "Vendor ILU vectors from reusable buffers" begin
    for T in (Float64, SVector{3, Float64})
        backend = CPU()
        unit = T <: Number ? one(T) : T(1, 1, 1)
        allocation = KAPreconditioners.backend_copy(backend, fill(unit, 8))
        prefix = KAPreconditioners.BackendBufferPrefix(view(allocation, 1:3), allocation)
        values = KAPreconditioners.vendor_ilu_vector(prefix)
        @test length(values) == 3 * (T <: Number ? 1 : 3)
        @test Array(values) == ones(length(values))
        fill!(values, 2.0)
        @test Array(allocation)[1:3] == fill(2unit, 3)
        @test Array(allocation)[4:8] == fill(unit, 5)
    end
end

function object_id_or_zero(value)
    return if isnothing(value)
        UInt(0)
    else
        objectid(value.nzval)
    end
end

function level_memory_ids(level)
    P = if isnothing(level.P)
        nothing
    else
        (objectid(level.P.rowptr), objectid(level.P.colval), objectid(level.P.nzval))
    end
    Pt = if isnothing(level.Pt)
        nothing
    else
        (objectid(level.Pt.offsets), objectid(level.Pt.fine_rows), objectid(level.Pt.p_indices))
    end
    G = if isnothing(level.galerkin)
        nothing
    else
        (
            objectid(level.galerkin.offsets), objectid(level.galerkin.p_left),
            objectid(level.galerkin.a_index), objectid(level.galerkin.p_right),
        )
    end
    symbolic = if isnothing(level.cf)
        nothing
    else
        (objectid(level.cf), objectid(level.coarse_map), objectid(level.strength))
    end
    return (
        A = (objectid(level.A.rowptr), objectid(level.A.colval), objectid(level.A.nzval)),
        P, Pt, G,
        work = (
            objectid(level.smoother.diagonal), objectid(level.smoother.temporary),
            objectid(level.residual), objectid(level.correction), objectid(level.rhs),
        ),
        symbolic,
    )
end

function poisson_2d(n, scale = 1.0)
    T = spdiagm(-1 => fill(-scale, n - 1), 0 => fill(4scale, n), 1 => fill(-scale, n - 1))
    E = spdiagm(-1 => fill(-scale, n - 1), 1 => fill(-scale, n - 1))
    return kron(sparse(I, n, n), T) + kron(E, sparse(I, n, n))
end

@testset "SparseLU setup and same-pattern resetup" begin
    A = poisson_2d(4)
    b = collect(1.0:size(A, 1))
    let backend = CPU()
        matrix = csr_matrix(A; backend)
        rhs = b
        F = KAPreconditioners.setup_sparse_lu(matrix)
        @test F isa SparseLU
        x = similar(rhs)
        ldiv!(x, F, rhs)
        @test Array(x) ≈ A \ b

        changed = csr_matrix(1.5A; backend)
        @test KAPreconditioners.resetup_sparse_lu!(F, changed) === F
        ldiv!(x, F, rhs)
        @test Array(x) ≈ (1.5A) \ b

        different = copy(A)
        different[1, 3] = 0.1
        @test_throws ArgumentError KAPreconditioners.resetup_sparse_lu!(
            F, csr_matrix(different; backend)
        )

        unpivoted = KAPreconditioners.setup_sparse_lu(matrix; pivoting = false)
        @test !unpivoted.factorization.pivoting
        ldiv!(x, unpivoted, rhs)
        @test Array(x) ≈ A \ b
    end
end

@testset "SparseLU row pivoting" begin
    # Resetup changes which row is selected as the first pivot while
    # preserving the CSR pattern, including its explicit zero diagonal.
    rows = [1, 1, 2, 2]
    cols = [1, 2, 1, 2]
    A = sparse(rows, cols, [0.0, 2.0, 3.0, 4.0], 2, 2)
    B = sparse(rows, cols, [5.0, 2.0, 3.0, 4.0], 2, 2)
    C = sparse([1, 2, 2], [2, 1, 2], [2.0, 3.0, 4.0], 2, 2)
    b = [1.0, 2.0]
    let backend = CPU()
        matrix = csr_matrix(A; backend)
        F = KAPreconditioners.setup_sparse_lu(matrix)
        @test F.factorization.pivoting
        rhs = b
        x = similar(rhs)
        ldiv!(x, F, rhs)
        @test Array(x) ≈ A \ b
        @test KAPreconditioners.resetup_sparse_lu!(
            F, csr_matrix(B; backend)
        ) === F
        ldiv!(x, F, rhs)
        @test Array(x) ≈ B \ b
        missing_diagonal = KAPreconditioners.setup_sparse_lu(csr_matrix(C; backend))
        ldiv!(x, missing_diagonal, rhs)
        @test Array(x) ≈ C \ b
    end
end

@testset "Float32 KA preconditioner scalars" begin
    A = poisson_2d(5, 1.0f0)
    @test eltype(A) === Float32
    @test KAPreconditioners.matrix_scalar_type(
        SVector{2, Float32}
    ) === Float32
    @test KAPreconditioners.candidate_count(
        Float32[1, 0.6, 0.4],
        ExtendedIInterpolation(0.25, 4, 2, true)
    ) == 2

    let backend = CPU()
        C = csr_matrix(A; backend = backend)
        @test eltype(C.nzval) === Float32
        strong = KAPreconditioners.strength(C, 0.25, 0.9)
        @test eltype(strong) === Bool

        rhs = ones(Float32, size(A, 1))
        b = rhs
        for config in (SPAI0(1, 0.7), ILU0(1, 0.7), DILU(1, 0.7))
            state = setup_smoother(C, config)
            @test eltype(state) === Float32
            @test KAPreconditioners.smoother_damping(state) === Float32(0.7)
            x = similar(b)
            KAPreconditioners.apply!(x, state, b)
            @test all(isfinite, Array(x))
        end

        H = setup_amg(
            C, AMGOptions(
                smoother = SPAI0(1, 0.7), coarse_size = 8
            )
        )
        @test eltype(H) === Float32
        @test all(level -> eltype(level.A.nzval) === Float32, H.levels)
        @test KAPreconditioners.smoother_damping(
            H.levels[1].smoother
        ) === Float32(0.7)
    end
end

function sparse_prolongation(P)
    rowptr = Array(P.rowptr)
    nnz = Int(rowptr[P.nrow + 1]) - 1
    rows = Int[]
    for i in 1:P.nrow, _ in rowptr[i]:(rowptr[i + 1] - 1)
        push!(rows, i)
    end
    return sparse(rows, Array(P.colval)[1:nnz], Array(P.nzval)[1:nnz], P.nrow, P.ncol)
end

@testset "SPAI0 row norms at extreme real scales" begin
    base = sparse([4.0 -1 0 0; -2 5 -1 0; 0 -1 3 0; 0 0 0 0])
    for (T, small, large) in ((Float32, 1.0f-25, 1.0f25), (Float64, 1.0e-200, 1.0e200))
        A = SparseMatrixCSC{T, Int}(base)
        config = SPAI0(1, 0.7)
        expected = T(0.7) .* T[4 / 17, 5 / 30, 3 / 10, 0]
        state = setup_smoother(csr_matrix(A), config)
        for scale in (small, -small, large, -large)
            C = csr_matrix(scale * A)
            update_smoother!(state, C)
            @test all(isfinite, state.diagonal)
            @test scale .* state.diagonal ≈ expected
            @test state * (scale .* ones(T, 4)) ≈ expected

            # Exercise the shared setup kernel as well as the CPU row loop.
            d = fill(T(NaN), 4)
            KAPreconditioners.spai0_setup_kernel!(CPU(), 128)(
                d, C.rowptr, C.colval, C.nzval, T(0.7), state.scaling, 4; ndrange = 4
            )
            KernelAbstractions.synchronize(CPU())
            @test scale .* d ≈ expected
        end

        A = SparseMatrixCSC{T, Int}(poisson_2d(4))
        options = AMGOptions(coarse_size = 3)
        H = setup_amg(A, options)
        rhs = ones(T, size(A, 1))
        expected_solution = H * rhs
        for scale in (small, large)
            fresh = setup_amg(scale * A, options)
            @test fresh * (scale .* rhs) ≈ expected_solution
            resetup_amg!(H, scale * A, :sparsity)
            @test H * (scale .* rhs) ≈ expected_solution
        end
    end
end

@testset "SPAI0 exact scalar types" begin
    for (diagonal, expected) in (
            (ones(Int, 2), ones(Int, 2)),
            (Rational{Int}[2 // 1, 3 // 1], Rational{Int}[1 // 2, 1 // 3]),
        )
        T = eltype(diagonal)
        C = csr_matrix(spdiagm(0 => diagonal))
        state = setup_smoother(C, SPAI0())
        @test state.diagonal == expected
        @test state * ones(T, 2) == expected
        # Rational arithmetic is supported by the host setup path above.
        # Its checked exception paths cannot be lowered by KA's compiled CPU backend.
        if T <: Integer
            coefficients = zeros(T, 2)
            KAPreconditioners.spai0_setup_kernel!(CPU(), 128)(
                coefficients, C.rowptr, C.colval, C.nzval, one(T), state.scaling, 2; ndrange = 2
            )
            KernelAbstractions.synchronize(CPU())
            @test coefficients == expected
        end
    end
end

function test_galerkin(H)
    for l in 1:(length(H.levels) - 1)
        fine = KAPreconditioners.sparse_matrix(H.levels[l].A)
        coarse = KAPreconditioners.sparse_matrix(H.levels[l + 1].A)
        P = sparse_prolongation(H.levels[l].P)
        @test Matrix(coarse) ≈ Matrix(P' * fine * P) rtol = 1.0e-11 atol = 1.0e-12
    end
    return
end

@testset "csr_matrix" begin
    A = poisson_2d(5)
    C = csr_matrix(A)
    @test C isa Jutul.StaticSparsityMatrixCSR
    @test size(C) == size(A)
    @test Matrix(KAPreconditioners.sparse_matrix(C)) ≈ Matrix(A)
    @test C !== csr_matrix(A)
    @test eltype(C.rowptr) == Int32
    @test eltype(csr_matrix(A; index_type = Int64).rowptr) == Int64
    @test KAPreconditioners.matrix_batch_size(C) == 128
    @test KAPreconditioners.matrix_batch_size(
        csr_matrix(A; block_size = 32)
    ) == 32
    x = collect(1.0:size(A, 1))
    y = similar(x)
    mul!(y, C, x)
    @test y ≈ A * x

    # Direct conversion must retain rectangular dimensions, empty rows, complex
    # values, and sorted column indices for either supported index width.
    R = sparse(
        [1, 1, 3, 5], [4, 1, 2, 3],
        ComplexF64[2 + im, -1, 3 - im, 4], 5, 4
    )
    for index_type in (Int32, Int64)
        CR = csr_matrix(R; index_type = index_type)
        @test size(CR) == size(R)
        @test isapprox(Matrix(KAPreconditioners.sparse_matrix(CR)), Matrix(R))
        @test all(i -> issorted(CR.colval[nzrange(CR, i)]), 1:size(R, 1))
    end
end

@testset "Jutul preconditioner wrappers" begin
    A = poisson_2d(6)
    b = ones(size(A, 1))
    context = DefaultContext()

    @test AMGPreconditioner().options.smoother isa SPAI0
    @test AMGPreconditioner().options.interpolation isa ExtendedIInterpolation
    @test AMGPreconditioner(:aggregation).options.interpolation isa ConstantInterpolation
    @test AMGPreconditioner(:ruge_stuben).options.interpolation isa ClassicalInterpolation

    vendor = KASmootherPreconditioner(:vendor_ilu)
    @test vendor.config isa VendorILU
    @test_throws ArgumentError Jutul.update_preconditioner!(
        vendor, A, b, context, nothing
    )

    for preconditioner in (
            AMGPreconditioner(:ruge_stuben; coarse_size = 10),
            KASmootherPreconditioner(:spai0),
            KASmootherPreconditioner(:gauss_seidel),
            KASmootherPreconditioner(:ilu0),
            KASmootherPreconditioner(:dilu),
        )
        Jutul.update_preconditioner!(preconditioner, A, b, context, nothing)
        x = zeros(size(A, 1))
        Jutul.apply!(x, preconditioner, b)
        @test norm(b - A * x) < norm(b)

        B = copy(A)
        nonzeros(B) .*= 1.1
        Jutul.partial_update_preconditioner!(
            preconditioner, B, b, context, nothing
        )
        fill!(x, 0.0)
        Jutul.apply!(x, preconditioner, b)
        @test norm(b - B * x) < norm(b)
    end
end

@testset "AMG wrapper reuse modes refresh smoothers" begin
    A = poisson_2d(12)
    b = ones(size(A, 1))
    context = DefaultContext()
    preconditioner = AMGPreconditioner(
        :ruge_stuben;
        smoother_type = :ilu0,
        coarse_size = 10,
        reuse = :none,
        reuse_partial = :operators
    )
    Jutul.update_preconditioner!(preconditioner, A, b, context, nothing)

    hierarchy = preconditioner.factor
    old_levels = copy(hierarchy.levels)
    old_smoother_values = [copy(level.smoother.factors) for level in old_levels]
    B = copy(A)
    nonzeros(B) .*= 1.1
    Jutul.partial_update_preconditioner!(
        preconditioner, B, b, context, nothing
    )

    @test preconditioner.factor === hierarchy
    @test all(
        hierarchy.levels[i].smoother === old_levels[i].smoother
            for i in eachindex(old_levels)
    )
    @test all(
        old_smoother_values[i] != hierarchy.levels[i].smoother.factors
            for i in eachindex(old_levels)
    )

    partial_levels = copy(hierarchy.levels)
    Jutul.update_preconditioner!(preconditioner, A, b, context, nothing)
    @test preconditioner.factor === hierarchy
    @test all(
        hierarchy.levels[i].smoother !== partial_levels[i].smoother
            for i in eachindex(partial_levels)
    )
end

@testset "KernelAbstractions CPU backend compatibility" begin
    # Explicit and inferred CPU backends use the same Array storage.
    A = poisson_2d(4)
    ordinary = csr_matrix(A)
    explicit_backend = KernelAbstractions.CPU()
    explicit_matrix = csr_matrix(
        copy(ordinary.rowptr), copy(ordinary.colval), copy(ordinary.nzval),
        size(ordinary, 1), size(ordinary, 2); backend = explicit_backend
    )
    b = ones(size(A, 1))

    for config in (SPAI0(), GaussSeidel(), ILU0(), DILU())
        smoother = setup_smoother(explicit_matrix, config)
        @test update_smoother!(smoother, ordinary) === smoother
        x = zeros(size(A, 1))
        KAPreconditioners.apply!(x, smoother, b)
        @test all(isfinite, x)
    end

    hierarchy = setup_amg(explicit_matrix, AMGOptions(coarse_size = 4))
    @test resetup_amg!(hierarchy, ordinary) === hierarchy
    x = zeros(size(A, 1))
    KAPreconditioners.apply!(x, hierarchy, b)
    @test norm(b - A * x) < norm(b)

    cpu_minbatch = 7
    threshold_matrix = csr_matrix(
        copy(ordinary.rowptr), copy(ordinary.colval), copy(ordinary.nzval),
        size(ordinary, 1), size(ordinary, 2);
        backend = KernelAbstractions.CPU(), block_size = cpu_minbatch
    )
    threshold_hierarchy = setup_amg(
        threshold_matrix, AMGOptions(coarse_size = 4)
    )
    @test threshold_hierarchy.block_size == cpu_minbatch
    @test all(
        minbatch(level.A) == cpu_minbatch
            for level in threshold_hierarchy.levels
    )
    @test all(
        level.smoother.block_size == cpu_minbatch
            for level in threshold_hierarchy.levels
    )
end

@testset "Extended+i truncation preserves row sums" begin
    A = sparse(
        [1, 1, 1, 1, 1, 2, 3, 4, 5],
        [1, 2, 3, 4, 5, 2, 3, 4, 5],
        [20.0, -1.0, -2.0, -3.0, -4.0, 1.0, 1.0, 1.0, 1.0],
        5, 5
    )
    C = csr_matrix(A)
    cf = Int8[-1, 1, 1, 1, 1]
    cmap = Int32[0, 1, 2, 3, 4]
    strong = falses(length(C.nzval))
    for k in nzrange(C, 1)
        strong[k] = C.colval[k] != 1
    end
    full = KAPreconditioners.build_prolongation(
        C, cf, cmap, 4, strong, ExtendedIInterpolation(0.0, 4, 2, false)
    )
    truncated = KAPreconditioners.build_prolongation(
        C, cf, cmap, 4, strong, ExtendedIInterpolation(0.0, 2, 2, true)
    )
    full_row = full.nzval[full.rowptr[1]:(full.rowptr[2] - 1)]
    truncated_row = truncated.nzval[
        truncated.rowptr[1]:(truncated.rowptr[2] - 1),
    ]
    @test length(truncated_row) == 2
    @test sum(full_row) ≈ 0.5
    @test sum(truncated_row) ≈ sum(full_row)
end

@testset "AMG interpolation tuning defaults" begin
    @test ClassicalInterpolation().norm_p == ExtendedIInterpolation().norm_p == 1
    @test ClassicalInterpolation().rescale
    @test ExtendedIInterpolation(0.0, 0).max_elements == 0
    @test AMGPreconditioner(:ruge_stuben).options.coarsening.theta == RugeStuben().theta
    @test AMGPreconditioner(:hmis).options.coarsening.theta == HMIS().theta
    @test !AMGPreconditioner(:ruge_stuben; second_pass = false).options.coarsening.second_pass
    @test_throws ArgumentError AMGPreconditioner(:hmis; second_pass = false)

    # A factor of 0.3 retains the weight 0.4 relative to a maximum of 1.
    A = sparse([1, 1, 1, 2, 3], [1, 2, 3, 2, 3], [10.0, -1.0, -0.4, 1.0, 1.0], 3, 3)
    C = csr_matrix(A)
    cf, cmap = Int8[-1, 1, 1], Int32[0, 1, 2]
    strong = KAPreconditioners.strength(C, 0.25, 1.0)
    for interpolation in (ClassicalInterpolation, ExtendedIInterpolation)
        P = KAPreconditioners.build_prolongation(C, cf, cmap, 2, strong, interpolation(0.3))
        @test P.rowptr[2] - P.rowptr[1] == 2
        # Explicit squared-magnitude truncation retains the previous semantics.
        P2 = KAPreconditioners.build_prolongation(C, cf, cmap, 2, strong, interpolation(0.3, 0, 2))
        @test P2.rowptr[2] - P2.rowptr[1] == 1
        @test sum(P2.nzval[P2.rowptr[1]:(P2.rowptr[2] - 1)]) ≈ 0.14
    end
end

@testset "Interpolation truncation across weight scales" begin
    cf, cmap = Int8[-1, 1, 1], Int32[0, 1, 2]
    for (T, small) in ((Float32, 1.0f-25), (Float64, 1.0e-200))
        for diagonal in (small, inv(small))
            A = sparse(T[diagonal -0.4 -1; 0 1 0; 0 0 1])
            C = csr_matrix(A)
            strong = KAPreconditioners.strength(C, 0.25, 1.0; strength_type = :signed)
            for interpolation in (ClassicalInterpolation, ExtendedIInterpolation),
                    rescale in (false, true), (truncation, maximum) in ((0.3, 0), (0.0, 1))
                config = interpolation(truncation, maximum, 2, rescale)
                P = KAPreconditioners.build_prolongation(C, cf, cmap, 2, strong, config)
                row = P.rowptr[1]:(P.rowptr[2] - 1)
                @test P.colval[row] == Int32[2]
                @test diagonal * only(P.nzval[row]) ≈ (rescale ? T(1.4) : one(T))
            end
        end
        @test KAPreconditioners.candidate_count(
            zeros(T, 3), ExtendedIInterpolation(0.3, 0, 2)
        ) == 3
    end
end

function test_numeric_interpolation_tuning(backend)
    # Include a strong F-F edge, weak entries, and a distance-two-only coarse
    # point. The correct untruncated row sums are deliberately below one.
    A = sparse(
        [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 4, 5, 6],
        [1, 2, 3, 4, 6, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6],
        [10.0, -2.0, -1.0, -1.5, -0.1, -1.0, 4.0, -0.5, -0.75, -2.0, 0.25, 1.0, 1.0, 1.0, 1.0],
        6, 6
    )
    cf, cmap = Int8[-1, -1, 1, 1, 1, 1], Int32[0, 0, 1, 2, 3, 4]
    C = csr_matrix(A)
    strong = KAPreconditioners.strength(C, 0.25, 1.0)
    for interpolation in (ClassicalInterpolation, ExtendedIInterpolation), rescale in (false, true)
        config = interpolation(0.0, 1, 1, rescale)
        P = KAPreconditioners.build_prolongation(C, cf, cmap, 4, strong, config)
        D = csr_matrix(A; backend = backend)
        dcf = KAPreconditioners.backend_copy(backend, cf)
        dmap = KAPreconditioners.backend_copy(backend, cmap)
        ds = KAPreconditioners.backend_copy(backend, strong)
        dp = KAPreconditioners.backend_copy(backend, P.nzval)
        drp = KAPreconditioners.backend_copy(backend, P.rowptr)
        dcv = KAPreconditioners.backend_copy(backend, P.colval)
        k! = KAPreconditioners.update_interpolation_p_kernel!(backend, 128)
        k!(
            dp, drp, dcv, D.rowptr, D.colval, D.nzval, dcf, dmap, ds,
            config isa ExtendedIInterpolation, rescale, 6; ndrange = 6
        )
        KAPreconditioners.synchronize_backend(backend)
        @test Array(dp) ≈ P.nzval

        # Change coefficients while retaining the old interpolation pattern.
        B = copy(A)
        B[1, 1] = 12.0
        B[1, 3] = -1.2
        B[2, 5] = -2.5
        BC = csr_matrix(B)
        full = KAPreconditioners.build_prolongation(BC, cf, cmap, 4, strong, interpolation(0.0, 0, 1, false))
        expected = copy(P.nzval)
        for i in 1:6
            full_row = full.rowptr[i]:(full.rowptr[i + 1] - 1)
            kept_row = P.rowptr[i]:(P.rowptr[i + 1] - 1)
            for pidx in kept_row
                q = findfirst(q -> full.colval[q] == P.colval[pidx], full_row)
                expected[pidx] = full.nzval[full_row[q]]
            end
            if rescale && !isempty(kept_row)
                expected[kept_row] .*= sum(full.nzval[full_row]) / sum(expected[kept_row])
            end
        end
        DB = csr_matrix(B; backend = backend)
        k!(
            dp, drp, dcv, DB.rowptr, DB.colval, DB.nzval, dcf, dmap, ds,
            config isa ExtendedIInterpolation, rescale, 6; ndrange = 6
        )
        KAPreconditioners.synchronize_backend(backend)
        @test Array(dp) ≈ expected
        if backend isa CPU
            KAPreconditioners.update_cpu_prolongation!(P, BC, cf, cmap, strong, config, nothing)
            @test P.nzval ≈ expected
        end
    end
    return
end

@testset "Interpolation rescaling during numeric updates" begin
    test_numeric_interpolation_tuning(CPU())
end

function test_classical_interpolation_regressions(backend)
    config = ClassicalInterpolation()
    # Both diagonal signs must exclude same-sign coarse couplings in the
    # strong F-neighbor row. Long rows also exercise the CPU candidate path.
    for sign in (1.0, -1.0), nweak in (0, 14)
        n = 4 + nweak
        A = spdiagm(0 => fill(4.0, n))
        A[1:4, 1:4] = [4.0 -1 -1 -1; -1 4 -2 1; -1 -2 4 -1; -1 1 -1 4]
        for j in 5:n
            A[1, j] = 0.01
        end
        A *= sign
        C = csr_matrix(A)
        cf = vcat(Int8[-1, -1], ones(Int8, n - 2))
        cmap = vcat(Int32[0, 0], Int32.(1:(n - 2)))
        strong = KAPreconditioners.strength(C, 0.25, 1.0; strength_type = :signed)
        P = KAPreconditioners.build_prolongation(C, cf, cmap, n - 2, strong, config)
        row = P.rowptr[1]:(P.rowptr[2] - 1)
        expected = [2.0, 1.0] ./ (4.0 + 0.01 * nweak)
        @test P.colval[row] == Int32[1, 2]
        @test P.nzval[row] ≈ expected

        # The positive coupling now exactly cancels the negative one if the
        # sign filter is missing. It must not change this interpolation row.
        B = copy(A)
        B[2, 4] = 2sign
        BC = csr_matrix(B)
        if backend isa CPU
            KAPreconditioners.update_cpu_prolongation!(P, BC, cf, cmap, strong, config, nothing)
            @test P.nzval[row] ≈ expected
        end
        D = csr_matrix(B; backend)
        dp = KAPreconditioners.backend_copy(backend, P.nzval)
        drp = KAPreconditioners.backend_copy(backend, P.rowptr)
        dcv = KAPreconditioners.backend_copy(backend, P.colval)
        dcf = KAPreconditioners.backend_copy(backend, cf)
        dmap = KAPreconditioners.backend_copy(backend, cmap)
        ds = KAPreconditioners.backend_copy(backend, strong)
        KAPreconditioners.update_interpolation_p_kernel!(backend, 128)(
            dp, drp, dcv, D.rowptr, D.colval, D.nzval, dcf, dmap, ds,
            false, true, n; ndrange = n
        )
        KAPreconditioners.synchronize_backend(backend)
        @test Array(dp)[row] ≈ expected
    end

    # This SPD matrix has a zero effective diagonal in row 1: its weak
    # connection -1 cancels the diagonal. Hypre sets classical weights to zero.
    A = sparse([1.0 -2 -1 0 0; -2 100 0 -10 0; -1 0 100 0 -10; 0 -10 0 100 0; 0 0 -10 0 100])
    @test isposdef(Matrix(A))
    C = csr_matrix(A)
    strong = KAPreconditioners.strength(C, 0.5, 1.0; strength_type = :signed)
    cf, cmap, nc = KAPreconditioners.cf_split(C, strong, RugeStuben(0.5))
    @test cf[1] == -1
    for scale in (1.0, 3.0, 1.0e-20, 1.0e20)
        C = csr_matrix(scale * A)
        P = KAPreconditioners.build_prolongation(C, cf, cmap, nc, strong, config)
        row = P.rowptr[1]:(P.rowptr[2] - 1)
        @test !isempty(row)
        @test all(iszero, P.nzval[row])
        if backend isa CPU
            fill!(P.nzval, NaN)
            KAPreconditioners.update_cpu_prolongation!(P, C, cf, cmap, strong, config, nothing)
            @test all(iszero, P.nzval[row])
        end
        D = csr_matrix(scale * A; backend)
        dp = KAPreconditioners.backend_copy(backend, fill(NaN, length(P.nzval)))
        KAPreconditioners.update_interpolation_p_kernel!(backend, 128)(
            dp, KAPreconditioners.backend_copy(backend, P.rowptr),
            KAPreconditioners.backend_copy(backend, P.colval),
            D.rowptr, D.colval, D.nzval,
            KAPreconditioners.backend_copy(backend, cf),
            KAPreconditioners.backend_copy(backend, cmap),
            KAPreconditioners.backend_copy(backend, strong),
            false, true, 5; ndrange = 5
        )
        KAPreconditioners.synchronize_backend(backend)
        @test all(iszero, Array(dp)[row])
    end
    return
end

@testset "Classical interpolation sign and zero-diagonal handling" begin
    test_classical_interpolation_regressions(CPU())
end

@testset "AMG strength selection" begin
    A = sparse([1, 1, 1, 2, 2, 3], [1, 2, 3, 2, 3, 3], [5.0, -1.0, 2.0, 3.0, 1.0, 1.0], 3, 3)
    C = csr_matrix(A)
    for mode in (:signed_fallback, :signed, :absolute)
        backend = CPU()
        D = csr_matrix(A; backend = backend)
        strong = Array(KAPreconditioners.strength(D, 0.25, 1.0; strength_type = mode))
        expected = KAPreconditioners.strength(C, 0.25, 1.0; strength_type = mode)
        @test strong == expected
        by_edge = Dict((i, Int(C.colval[k])) => strong[k] for i in 1:3 for k in nzrange(C, i))
        @test by_edge[(1, 2)]
        @test by_edge[(1, 3)] == (mode == :absolute)
        @test by_edge[(2, 3)] == (mode != :signed)
    end
    @test AMGPreconditioner(; strength_type = :absolute).options.strength_type == :absolute
    @test_throws ArgumentError setup_amg(A, AMGOptions(strength_type = :invalid))
end

@testset "AMG strength is invariant under real scaling" begin
    # Include same-sign off-diagonals: falling back to absolute strength
    # after a sign-product underflow would silently introduce extra edges.
    A = sparse([4.0 -1 2; -1 4 -2; 2 -2 4])
    for (T, small, large) in ((Float32, 1.0f-25, 1.0f25), (Float64, 1.0e-200, 1.0e200))
        C = csr_matrix(SparseMatrixCSC{T, Int}(A))
        for mode in (:signed, :signed_fallback, :absolute)
            expected = KAPreconditioners.strength(C, 0.25, 1.0; strength_type = mode)
            cf, cmap, nc = KAPreconditioners.cf_split(C, expected, HMIS(0.25))
            for scale in (small, -small, large, -large)
                scaled = csr_matrix(scale * SparseMatrixCSC{T, Int}(A))
                strong = KAPreconditioners.strength(scaled, 0.25, 1.0; strength_type = mode)
                @test strong == expected
                @test KAPreconditioners.cf_split(scaled, strong, HMIS(0.25)) == (cf, cmap, nc)
            end
        end
    end
end

@testset "Jutul simulation with KA AMG" begin
    grid = CartesianMesh((3, 3), (1.0, 1.0))
    model = SimulationModel(DiscretizedDomain(grid), SimpleHeatSystem())
    initial_state = setup_state(model, Dict(:T => collect(range(0.0, 1.0; length = 9))))
    simulator = Simulator(model; state0 = initial_state)
    linear_solver = GenericKrylov(
        :bicgstab;
        preconditioner = AMGPreconditioner(
            :aggregation;
            coarse_size = 4
        )
    )
    states, = simulate(simulator, [1.0]; linear_solver, info_level = -1)
    @test length(states) == 1
end

@testset "coarsening and pure cycles" begin
    A = poisson_2d(14)
    b = ones(size(A, 1))
    configurations = (
        AMGOptions(coarsening = Aggregation(0.25), coarse_size = 12),
        AMGOptions(coarsening = RugeStuben(0.25), coarse_size = 12),
        AMGOptions(
            coarsening = HMIS(0.5),
            interpolation = ExtendedIInterpolation(0.0, 4, 2, false),
            coarse_size = 12
        ),
    )
    @test configurations[1].interpolation isa ConstantInterpolation
    @test configurations[2].interpolation isa ClassicalInterpolation
    @test configurations[3].interpolation isa ExtendedIInterpolation
    for options in configurations
        H = setup_amg(A, options)
        @test length(H.levels) >= 2
        @test H.levels[end].coarse_solver isa KAPreconditioners.CoarseLUState
        x = zeros(size(A, 1))
        r0 = norm(b - A * x)
        for _ in 1:4
            cycle!(x, H, b)
        end
        @test norm(b - A * x) < r0
    end
end

@testset "Ruge-Stuben splitting invariants" begin
    # A directed strength graph must not make a point fine merely because a
    # coarse point depends on it. Every F point needs an outgoing strong path
    # to a C point for classical interpolation.
    directed = sparse(
        [1, 1, 2, 3, 3, 4, 4],
        [1, 2, 2, 1, 3, 1, 4],
        [2.0, -1.0, 2.0, -1.0, 2.0, -1.0, 2.0], 4, 4
    )
    C = csr_matrix(directed)
    strong = KAPreconditioners.strength(C, 0.25, 1.0)
    cf, cmap, nc = KAPreconditioners.cf_split(C, strong, RugeStuben())
    P = KAPreconditioners.build_prolongation(
        C, cf, cmap, nc, strong, ClassicalInterpolation()
    )
    @test cf[2] == -3
    @test P.rowptr[2] == P.rowptr[3]
    @test all(i -> cf[i] == -3 || P.rowptr[i + 1] > P.rowptr[i], eachindex(cf))
    @test all(eachindex(cf)) do i
        cf[i] != -1 || any(nzrange(C, i)) do k
            strong[k] && cf[C.colval[k]] == 1
        end
    end

    # The second RS pass enforces C2: strongly connected F points share a
    # direct strong C neighbor. The first pass alone violates C2 on this graph.
    edges = [(1, 3), (1, 5), (1, 7), (2, 4), (2, 6), (2, 8), (3, 4)]
    rows, cols, values = collect(1:8), collect(1:8), fill(4.0, 8)
    for (i, j) in edges
        push!(rows, i, j)
        push!(cols, j, i)
        push!(values, -1.0, -1.0)
    end
    C = csr_matrix(sparse(rows, cols, values, 8, 8))
    strong = KAPreconditioners.strength(C, 0.25, 1.0)
    first_cf, _, first_nc = KAPreconditioners.cf_split(C, strong, RugeStuben(; second_pass = false))
    @test first_nc == 2
    @test first_cf[3] == first_cf[4] == -1
    cf, _, nc = KAPreconditioners.cf_split(C, strong, RugeStuben())
    @test nc == 3
    hmis = setup_amg(C, AMGOptions(coarsening = HMIS(0.25), coarse_size = 2, max_row_sum = 1.0))
    @test hmis.levels[1].P.ncol == 2
    classical_hmis = setup_amg(
        C, AMGOptions(
            coarsening = HMIS(0.25), interpolation = ClassicalInterpolation(),
            coarse_size = 2, max_row_sum = 1.0
        )
    )
    @test classical_hmis.levels[1].cf == cf
    for i in eachindex(cf)
        cf[i] == -1 || continue
        coarse = Set(
            C.colval[k] for k in nzrange(C, i)
                if strong[k] && cf[C.colval[k]] == 1
        )
        for k in nzrange(C, i)
            j = C.colval[k]
            strong[k] && cf[j] == -1 || continue
            @test any(nzrange(C, j)) do q
                strong[q] && C.colval[q] in coarse
            end
        end
    end
end

@testset "Aggressive path counts and interpolation controls" begin
    # C1 reaches C4 through two distinct F points and C5 directly. HYPRE
    # gives the direct edge weight two in its path-count graph.
    A = sparse([1, 1, 1, 2, 3], [2, 3, 5, 4, 4], fill(-1.0, 5), 5, 5)
    C = csr_matrix(A)
    cf, cmap = Int8[1, -1, -1, 1, 1], Int32[1, 0, 0, 2, 3]
    for paths in (1, 2)
        graph, _ = KAPreconditioners.second_strength_graph(C, trues(5), cf, cmap, 3, paths)
        @test graph.colval == Int32[2, 3]
    end
    graph, _ = KAPreconditioners.second_strength_graph(C, trues(5), cf, cmap, 3, 3)
    @test isempty(graph.colval)

    A = poisson_2d(14)
    aggressive_interp = ExtendedIInterpolation(0.3, 2)
    options = AMGOptions(
        aggressive_levels = 1, aggressive_num_paths = 2,
        aggressive_interpolation = aggressive_interp, coarse_size = 8
    )
    @test KAPreconditioners.interpolation_for_level(options, 1) === aggressive_interp
    @test KAPreconditioners.interpolation_for_level(options, 2) === options.interpolation
    inherited = AMGOptions(coarsening = RugeStuben(), aggressive_levels = 1)
    @test KAPreconditioners.interpolation_for_level(inherited, 1) isa TwoStageExtendedIInterpolation
    @test KAPreconditioners.interpolation_for_level(inherited, 1).final.max_elements == 0
    wrapper = AMGPreconditioner(;
        aggressive_levels = 1, aggressive_num_paths = 2,
        aggressive_interpolation = aggressive_interp
    )
    @test wrapper.options.aggressive_num_paths == 2
    @test wrapper.options.aggressive_interpolation === aggressive_interp
    let backend = CPU()
        D = csr_matrix(A; backend = backend)
        H = setup_amg(D, options)
        P = H.levels[1].P
        @test maximum(diff(Array(P.rowptr))) <= 2
        previous = Array(P.nzval)
        resetup_amg!(H, D, :sparsity)
        @test Array(P.nzval) ≈ previous
        test_galerkin(H)
        b = KAPreconditioners.backend_copy(backend, ones(size(A, 1)))
        x = KAPreconditioners.backend_zeros(backend, Float64, size(A, 1))
        for _ in 1:4
            cycle!(x, H, b)
        end
        @test norm(ones(size(A, 1)) - A * Array(x)) < sqrt(size(A, 1))
    end
    @test_throws ArgumentError setup_amg(A, AMGOptions(aggressive_num_paths = 0))
    @test_throws ArgumentError setup_amg(A, AMGOptions(aggressive_interpolation = ClassicalInterpolation()))
    @test_throws ArgumentError setup_amg(A, AMGOptions(coarsening = Aggregation(), aggressive_num_paths = 2))
    @test_throws ArgumentError setup_amg(A, AMGOptions(coarsening = Aggregation(), aggressive_interpolation = aggressive_interp))
end

@testset "RS/HMIS rows without strong dependencies" begin
    # Row 1 has incoming dependencies but no outgoing strong edges. Hypre
    # excludes it as SF_PT; row 2 must not lump its coupling into the diagonal.
    A = sparse([1.0 0 0 0; -1 3 -1 0; 0 -1 3 -1; 0 0 -1 3])
    C = csr_matrix(A)
    strong = KAPreconditioners.strength(C, 0.25, 1.0)
    expected_cf = Int8[-3, -1, 1, -1]
    for coarsening in (RugeStuben(), HMIS(0.25))
        cf, cmap, nc = KAPreconditioners.cf_split(C, strong, coarsening)
        @test cf == expected_cf
        @test cmap == Int32[0, 0, 1, 0]
        @test nc == 1
        for interpolation in (ClassicalInterpolation(), ExtendedIInterpolation()),
                aggressive_levels in (0, 1)
            options = AMGOptions(;
                coarsening, interpolation, aggressive_levels,
                coarse_size = 1, max_levels = 2, max_row_sum = 1.0
            )
            H = setup_amg(A, options)
            level = H.levels[1]
            stage_cf = aggressive_levels == 1 ? Int8[-1, -1, 1, -1] : expected_cf
            @test level.cf == stage_cf
            @test vec(Matrix(sparse_prolongation(level.P))) ≈ [0, 1 / 3, 1, 1 / 3]
            resetup_amg!(H, 2A, :sparsity)
            @test vec(Matrix(sparse_prolongation(level.P))) ≈ [0, 1 / 3, 1, 1 / 3]
            resetup_amg!(H, A, :memory)
            @test H.levels[1].cf == stage_cf
            test_galerkin(H)
        end
        # The legacy aggressive split must also retain the special F marker.
        cf, _, _ = KAPreconditioners.aggressive_cf_split(
            C, strong, coarsening, ExtendedIInterpolation()
        )
        @test cf == expected_cf
    end
end

@testset "RS first pass and HMIS bucket initialization" begin
    # A zero-influence point updates an earlier point into an occupied
    # maximum bucket. HYPRE keeps point 4 ahead of the updated point 3.
    A = sparse([6.0 -1 0 -1 0; 0 6 0 0 0; 0 0 6 -1 0; -1 0 0 6 0; 0 -1 -1 0 6])
    C = csr_matrix(A)
    strong = KAPreconditioners.strength(C, 0.25, 1.0)
    cf, _, nc = KAPreconditioners.cf_split(C, strong, HMIS(0.25))
    @test cf == Int8[-1, -3, -1, 1, -1]
    @test nc == 1

    # Disabling the classical second pass must retain the distance-two-only
    # F point 3. Premature coverage repair promotes it and changes the split.
    A = sparse([5.0 0 -1 0; 0 5 0 0; 0 0 5 -1; -1 0 0 5])
    C = csr_matrix(A)
    strong = KAPreconditioners.strength(C, 0.25, 1.0)
    coarsening = RugeStuben(; second_pass = false)
    cf, _, nc = KAPreconditioners.cf_split(C, strong, coarsening)
    @test cf == Int8[1, -3, -1, -1]
    @test nc == 1
    H = setup_amg(
        A, AMGOptions(;
            coarsening, interpolation = ExtendedIInterpolation(), max_row_sum = 1.0,
            coarse_size = 1, max_levels = 2
        )
    )
    @test vec(Matrix(sparse_prolongation(H.levels[1].P))) ≈ [1, 0, 0.2, 0.2]
    cf, _, _ = KAPreconditioners.cf_split(C, strong, RugeStuben())
    @test cf == Int8[1, -3, -1, 1]
end

function test_two_stage_interpolation(backend)
    # A seven-point chain gives C1={2,4,6}, C2={4}. P2 uses the original
    # rows 2 and 6: each has effective diagonal 2.5 and numerator -0.5.
    # Consequently the endpoints receive nonzero distance-three weights.
    A = spdiagm(-1 => fill(-1.0, 6), 0 => fill(4.0, 7), 1 => fill(-1.0, 6))
    options = AMGOptions(
        coarsening = RugeStuben(), aggressive_levels = 1,
        aggressive_interpolation = TwoStageExtendedIInterpolation(), coarse_size = 1,
        max_levels = 2
    )
    H = setup_amg(csr_matrix(A; backend), options)
    level = H.levels[1]
    plan = level.aggressive
    @test Array(plan.rows) == [2, 4, 6]
    @test findall(==(1), Array(level.cf)) == [4]
    @test Array(level.P.nzval) ≈ [0.05, 0.2, 0.3, 1.0, 0.3, 0.2, 0.05]
    @test sparse_prolongation(level.P) ≈ sparse_prolongation(plan.P1) * sparse_prolongation(plan.P2)

    # Uniform scaling must preserve strength and interpolation even below eps.
    for scale in (1.0e-20, 1.0e20)
        scaled = setup_amg(csr_matrix(scale * A; backend), options)
        @test Array(scaled.levels[1].strength) == Array(level.strength)
        @test Array(scaled.levels[1].P.nzval) ≈ Array(level.P.nzval)
        resetup_amg!(H, csr_matrix(scale * A; backend), :sparsity)
        @test Array(level.P.nzval) ≈ Array(scaled.levels[1].P.nzval)
    end

    # ExtPI normalizes special F markers before building P2. Row 5 must
    # include its coupling to point 6 in the partial interpolation diagonal.
    A = sparse(
        [
            4.0 0 0 -3 -0.5 0; 0 4 0 -0.2 0 -3; 0 0 4 -1 -3 0;
            0 -3 0 4 0 0; -2 0 0 -0.5 6 -3; 0 0 0 0 0 1
        ]
    )
    options = AMGOptions(
        coarsening = HMIS(0.25), aggressive_levels = 1,
        aggressive_interpolation = TwoStageExtendedIInterpolation(),
        coarse_size = 1, max_levels = 2, max_row_sum = 1.0
    )
    H = setup_amg(csr_matrix(A; backend), options)
    level = H.levels[1]
    @test Array(level.aggressive.first_cf) == Int8[-1, 1, -1, 1, 1, -3]
    @test Array(level.cf) == Int8[-1, 1, -1, 1, -1, -1]
    expected = [0 6 / 7; 1 0; 0 131 / 152; 0 1; 0 31 / 38; 0 0]
    @test Matrix(sparse_prolongation(level.P)) ≈ expected
    B = copy(A)
    B[5, 6] = -2
    updated = [0 6 / 7; 1 0; 0 145 / 208; 0 1; 0 31 / 52; 0 0]
    for mode in (:sparsity, :memory)
        resetup_amg!(H, csr_matrix(2B; backend), mode)
        @test Matrix(sparse_prolongation(H.levels[1].P)) ≈ updated
        test_galerkin(H)
    end

    # Nonuniform coefficient changes exercise both factors and final-product
    # truncation. With the same split/stencil, reuse must match a fresh build.
    n = 12
    T = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(4.0, n), 1 => fill(-1.0, n - 1))
    E = spdiagm(-1 => fill(-1.0, n - 1), 1 => fill(-1.0, n - 1))
    A = kron(sparse(I, n, n), T) + kron(E, sparse(I, n, n))
    B = A + spdiagm(0 => [0.2 + 0.1 * sin(i) for i in 1:size(A, 1)])
    for rescale in (false, true)
        interpolation = TwoStageExtendedIInterpolation(
            max_elements = 2,
            stage_max_elements = 2, rescale = rescale
        )
        options = AMGOptions(
            aggressive_levels = 1, aggressive_interpolation = interpolation,
            coarse_size = 1, max_levels = 2
        )
        H = setup_amg(csr_matrix(A; backend), options)
        fresh = setup_amg(csr_matrix(B; backend), options)
        P = H.levels[1].P
        pattern = (copy(Array(P.rowptr)), copy(Array(P.colval)))
        before = copy(Array(P.nzval))
        resetup_amg!(H, csr_matrix(B; backend), :sparsity)
        @test (Array(P.rowptr), Array(P.colval)) == pattern
        @test !(Array(P.nzval) ≈ before)
        # Candidate ranking may change, so compare the retained entries with
        # the complete product; preserve its full row sum when requested.
        full = sparse_prolongation(fresh.levels[1].aggressive.product)
        entries, all_columns, all_values = Array(P.rowptr), Array(P.colval), Array(P.nzval)
        for i in 1:P.nrow
            r = entries[i]:(entries[i + 1] - 1)
            columns = all_columns[r]
            expected = vec(Array(full[i, columns]))
            if rescale && !iszero(sum(expected))
                expected *= sum(full[i, :]) / sum(expected)
            end
            @test all_values[r] ≈ expected
        end
        @test KAPreconditioners.sparse_matrix(H.levels[2].A) ≈
            sparse_prolongation(P)' * B * sparse_prolongation(P)
        old_plan = H.levels[1].aggressive
        resetup_amg!(H, csr_matrix(B; backend), :memory)
        new_plan = H.levels[1].aggressive
        @test new_plan.P1.nzval === old_plan.P1.nzval
        @test new_plan.P2.nzval === old_plan.P2.nzval
        @test Array(H.levels[1].P.nzval) ≈ Array(fresh.levels[1].P.nzval)
    end
    return
end

@testset "Hypre two-stage aggressive interpolation" begin
    @test_throws ArgumentError TwoStageExtendedIInterpolation(stage_max_elements = -1)
    @test_throws ArgumentError setup_amg(
        poisson_2d(3),
        AMGOptions(interpolation = TwoStageExtendedIInterpolation())
    )
    let backend = CPU()
        test_two_stage_interpolation(backend)
    end
end

@testset "aggressive coarsening" begin
    A = poisson_2d(20)
    regular_options = AMGOptions(coarse_size = 12)
    explicit_default = AMGOptions(coarse_size = 12, aggressive_levels = 0)
    aggressive_options = AMGOptions(
        coarse_size = 12, aggressive_levels = 1
    )
    regular = setup_amg(A, regular_options)
    defaulted = setup_amg(A, explicit_default)
    aggressive = setup_amg(A, aggressive_options)

    @test AMGOptions().aggressive_levels == 0
    @test regular.levels[1].cf == defaulted.levels[1].cf
    @test regular.levels[1].P.rowptr == defaulted.levels[1].P.rowptr
    @test regular.levels[1].P.colval == defaulted.levels[1].P.colval
    @test aggressive.levels[1].P.ncol < regular.levels[1].P.ncol
    @test all(
        i -> aggressive.levels[1].P.rowptr[i + 1] >
            aggressive.levels[1].P.rowptr[i], 1:size(A, 1)
    )

    two_levels = setup_amg(
        A, AMGOptions(coarse_size = 12, aggressive_levels = 2)
    )
    @test two_levels.levels[2].P.ncol < aggressive.levels[2].P.ncol

    for coarsening in (RugeStuben(0.25), Aggregation(0.25))
        standard = setup_amg(
            A, AMGOptions(coarsening = coarsening, coarse_size = 12)
        )
        coarsened = setup_amg(
            A, AMGOptions(
                coarsening = coarsening, coarse_size = 12,
                aggressive_levels = 1
            )
        )
        @test coarsened.levels[1].P.ncol < standard.levels[1].P.ncol
    end

    b = ones(size(A, 1))
    x = zeros(size(A, 1))
    for _ in 1:4
        cycle!(x, aggressive, b)
    end
    @test norm(b - A * x) < norm(b)

    B = copy(A)
    B[1, 1] *= 1.2
    B[2, 2] *= 0.8
    @test resetup_amg!(aggressive, B, :sparsity) === aggressive
    test_galerkin(aggressive)
    @test resetup_amg!(aggressive, A, :memory) === aggressive
    @test aggressive.levels[1].P.ncol < regular.levels[1].P.ncol

    device = setup_amg(
        csr_matrix(A; backend = KernelAbstractions.CPU()), aggressive_options
    )
    @test device.levels[1].P.ncol == aggressive.levels[1].P.ncol
    device_x = zeros(size(A, 1))
    device_b = copy(b)
    for _ in 1:4
        cycle!(device_x, device, device_b)
    end
    @test norm(b - A * Array(device_x)) < norm(b)

    wrapper = AMGPreconditioner(; aggressive_levels = 1, coarse_size = 12)
    @test wrapper.options.aggressive_levels == 1
    @test_throws ArgumentError setup_amg(
        A, AMGOptions(aggressive_levels = -1)
    )
end

@testset "Aggressive aggregation with interleaved aggregates" begin
    # Aggregates 2 and 3 alternate in fine-row order and repeatedly depend on
    # aggregate 1. Each coarse dependency must occur only once.
    rows = [1, 2, 3, 4, 5, 6, 6, 1, 7]
    cols = [6, 6, 6, 6, 6, 1, 2, 7, 6]
    C = csr_matrix(sparse(rows, cols, fill(-1.0, length(rows)), 7, 7))
    aggregate = Int32[2, 3, 2, 3, 2, 1, 4]
    graph, strong = KAPreconditioners.contracted_strength_graph(
        C, trues(length(C.nzval)), aggregate, 4
    )
    @test graph.rowptr == Int32[1, 3, 5, 6, 7]
    @test graph.colval == Int32[2, 3, 1, 4, 1, 1]
    _, coarse_map, nc = KAPreconditioners.aggregation_split(graph, strong)
    @test nc == 1
    @test coarse_map == ones(Int32, 4)
end

@testset "coarse LU" begin
    @test AMGOptions().coarse_solver == :lu
    @test AMGOptions().coarse_size == 50
    M = [0.0 2.0 1.0; 1.0 1.0 0.0; 2.0 0.0 1.0]
    rhs = [1.0, -2.0, 3.0]
    factorization = lu!(copy(M))
    solution = similar(rhs)
    ldiv!(solution, factorization, rhs)
    @test M * solution ≈ rhs rtol = 1.0e-13 atol = 1.0e-13

    A = poisson_2d(10)
    H = setup_amg(A, AMGOptions(coarse_size = 10))
    b = ones(size(A, 1))
    x = zeros(size(A, 1))
    KAPreconditioners.apply!(x, H, b)
    fine = H.levels[end - 1]
    coarse = H.levels[end]
    @test Array(coarse.A * fine.correction) ≈ Array(fine.rhs) rtol = 1.0e-12 atol = 1.0e-12

    Hs = setup_amg(A, AMGOptions(coarse_size = 10, coarse_solver = :spai0))
    @test isnothing(Hs.levels[end].coarse_solver)
    @test_throws ArgumentError setup_amg(A, AMGOptions(coarse_solver = :invalid))
end

@testset "asymmetric Galerkin product" begin
    A = poisson_2d(8)
    A[1, 2] = -0.2
    A[2, 1] = -1.8
    A[10, 11] = -0.35
    A[11, 10] = -1.65
    H = setup_amg(A, AMGOptions(coarse_size = 8, max_row_sum = 0.9))
    test_galerkin(H)
end

@testset "in-place resetup" begin
    A = poisson_2d(12)
    H = setup_amg(A, AMGOptions(coarsening = HMIS(0.5), coarse_size = 10))
    array_ids = [(objectid(level.A.nzval), object_id_or_zero(level.P)) for level in H.levels]
    # Make preservation observable even if the replacement matrix is a scaled
    # version of the original one.
    H.levels[1].P.nzval[2] *= 0.9
    interpolation_values = map(H.levels) do level
        if isnothing(level.P)
            return nothing
        else
            return copy(level.P.nzval)
        end
    end
    B = copy(A)
    nonzeros(B) .*= 1.7
    resetup_amg!(H, B, :operators)
    @test array_ids == [(objectid(level.A.nzval), object_id_or_zero(level.P)) for level in H.levels]
    current_interpolation_values = map(H.levels) do level
        if isnothing(level.P)
            return nothing
        else
            return level.P.nzval
        end
    end
    @test interpolation_values == current_interpolation_values
    @test Array(H.levels[1].A.nzval) ≈ nonzeros(csr_matrix(B))
    test_galerkin(H)
    xb = zeros(size(B, 1))
    KAPreconditioners.apply!(xb, H, ones(size(B, 1)))
    @test Array(H.levels[end].A * H.levels[end - 1].correction) ≈
        Array(H.levels[end - 1].rhs) rtol = 1.0e-12 atol = 1.0e-12
    resetup_amg!(H, A, :sparsity)
    @test array_ids == [(objectid(level.A.nzval), object_id_or_zero(level.P)) for level in H.levels]
    @test H.levels[1].P.nzval != interpolation_values[1]
    test_galerkin(H)
    @test_throws ArgumentError resetup_amg!(H, spdiagm(0 => ones(size(A, 1))), :operators)

    memory_ids = [level_memory_ids(level) for level in H.levels]
    finest_id = objectid(H.levels[1].A.nzval)
    resetup_amg!(H, B, :memory)
    @test objectid(H.levels[1].A.nzval) == finest_id
    @test memory_ids == [level_memory_ids(level) for level in H.levels]
    resetup_amg!(H, A, :none)
    @test objectid(H.levels[1].A.nzval) != finest_id
end

@testset "symbolic memory reset and poisoned work buffers" begin
    A = poisson_2d(12)
    options = AMGOptions(coarsening = HMIS(0.5), coarse_size = 10)
    H = setup_amg(A, options)
    B = copy(A)
    rows = rowvals(B)
    @inbounds for j in axes(B, 2), p in nzrange(B, j)
        i = rows[p]
        factor = if i == j
            1.3
        elseif isodd(i + j)
            0.4
        else
            1.6
        end
        B.nzval[p] *= factor
    end
    resetup_amg!(H, B, :memory)
    @test isapprox(Matrix(KAPreconditioners.sparse_matrix(H.levels[1].A)), Matrix(B))
    test_galerkin(H)

    b = ones(size(B, 1))
    reference = zeros(size(B, 1))
    KAPreconditioners.apply!(reference, setup_amg(B, options), b)
    x = fill(NaN, size(B, 1))
    for level in H.levels
        fill!(level.smoother.temporary, NaN)
        fill!(level.residual, NaN)
        fill!(level.correction, NaN)
        fill!(level.rhs, NaN)
    end
    KAPreconditioners.apply!(x, H, b)
    @test all(isfinite, x)
    @test isapprox(x, reference; rtol = 1.0e-12, atol = 1.0e-12)

    # Level 1 is fixed by the discretization even though all coarse symbolic
    # data is rebuilt in :memory mode.
    level1_ids = (
        objectid(H.levels[1].A.rowptr),
        objectid(H.levels[1].A.colval), objectid(H.levels[1].A.nzval),
    )
    resetup_amg!(H, A, :memory)
    @test level1_ids == (
        objectid(H.levels[1].A.rowptr),
        objectid(H.levels[1].A.colval), objectid(H.levels[1].A.nzval),
    )
    @test isapprox(Matrix(KAPreconditioners.sparse_matrix(H.levels[1].A)), Matrix(A))
    test_galerkin(H)

    changed_graph = copy(A)
    changed_graph[1, end] = -0.05
    @test_throws ArgumentError resetup_amg!(H, changed_graph, :memory)
end

@testset "backend buffer capacity reuse" begin
    backend = KernelAbstractions.CPU()
    # Non-resizable storage exercises capacity reuse instead of Vector resizing.
    allocation = reinterpret(Int32, zeros(UInt8, 12 * sizeof(Int32)))
    shortened = KAPreconditioners.copy_reusing(
        allocation, collect(Int32, 1:7), backend
    )
    @test length(shortened) == 7
    @test KAPreconditioners.reusable_buffer(shortened) === allocation
    @test Array(shortened) == collect(Int32, 1:7)

    regrown = KAPreconditioners.copy_reusing(
        shortened, collect(Int32, 8:-1:1), backend
    )
    @test length(regrown) == 8
    @test KAPreconditioners.reusable_buffer(regrown) === allocation
    @test Array(regrown) == collect(Int32, 8:-1:1)

    tracker = Ref(0)
    expanded = KAPreconditioners.copy_reusing(
        regrown, collect(Int32, 1:16), backend;
        reallocation_tracker = tracker
    )
    expanded_allocation = KAPreconditioners.reusable_buffer(expanded)
    @test tracker[] == sizeof(Int32) * length(allocation)
    @test length(expanded) == 16
    @test length(expanded_allocation) > length(expanded)
    @test Array(expanded) == collect(Int32, 1:16)

    tracker[] = 0
    reused_expansion = KAPreconditioners.copy_reusing(
        expanded, collect(Int32, 17:-1:1), backend;
        reallocation_tracker = tracker
    )
    @test iszero(tracker[])
    @test KAPreconditioners.reusable_buffer(reused_expansion) ===
        expanded_allocation
    @test Array(reused_expansion) == collect(Int32, 17:-1:1)

    tracker[] = 0
    zero_buffer = KAPreconditioners.zeros_reusing(
        reinterpret(Float64, zeros(UInt8, 4 * sizeof(Float64))), backend, Float64, 7;
        reallocation_tracker = tracker
    )
    zero_allocation = KAPreconditioners.reusable_buffer(zero_buffer)
    @test tracker[] == sizeof(Float64) * 4
    @test length(zero_allocation) > length(zero_buffer)
    @test all(iszero, Array(zero_buffer))

    tracker[] = 0
    reused_zero_buffer = KAPreconditioners.zeros_reusing(
        zero_buffer, backend, Float64, 6;
        reallocation_tracker = tracker
    )
    @test iszero(tracker[])
    @test KAPreconditioners.reusable_buffer(reused_zero_buffer) ===
        zero_allocation

    large_matrix = csr_matrix(spdiagm(0 => fill(2.0, 12)); backend = backend)
    small_matrix = csr_matrix(spdiagm(0 => fill(2.0, 7)); backend = backend)
    smoother = setup_smoother(large_matrix, SPAI0())
    tracker[] = 0
    setup_smoother(
        small_matrix, SPAI0(); reuse = smoother,
        reallocation_tracker = tracker
    )
    @test iszero(tracker[])

end

@testset "standalone and Krylov solves" begin
    A = poisson_2d(18)
    b = ones(size(A, 1))
    H = setup_amg(A, AMGOptions(coarse_size = 12))
    x = zeros(size(A, 1))
    x, iterations = solve!(x, H, b; rtol = 1.0e-7, maxiter = 60)
    @test iterations <= 60
    @test norm(b - A * x) / norm(b) < 1.0e-6

    Hk = setup_amg(A, AMGOptions(coarse_size = 12))
    # Krylov's left-preconditioned stopping norm is not the true residual, so
    # request a tighter internal tolerance before checking the latter.
    xk, stats = gmres(A, b; M = Hk, ldiv = true, rtol = 1.0e-10, itmax = 100)
    @test norm(b - A * xk) / norm(b) < 1.0e-7
    @test stats.niter < 100
end

@testset "input validation" begin
    A = poisson_2d(4)
    H = setup_amg(A)
    @test_throws ArgumentError resetup_amg!(H, A, :invalid)
    @test_throws DimensionMismatch setup_amg(sparse(ones(3, 2)))
    @test_throws ArgumentError setup_amg(A, AMGOptions(max_row_sum = -0.1))
    @test_throws ArgumentError setup_amg(
        A, AMGOptions(
            coarsening = Aggregation(), interpolation = ClassicalInterpolation()
        )
    )
    @test_throws ArgumentError setup_amg(
        A, AMGOptions(
            coarsening = RugeStuben(), interpolation = ConstantInterpolation()
        )
    )
end

@testset "max row sum" begin
    A = sparse(
        [1, 1, 2, 2, 2, 3, 3],
        [1, 2, 1, 2, 3, 2, 3],
        [2.0, -0.1, -1.0, 2.0, -1.0, -1.0, 2.0], 3, 3
    )
    C = csr_matrix(A)
    original = copy(C.nzval)
    regular = Array(KAPreconditioners.strength(C, 0.25, 1.0))
    weakened = Array(KAPreconditioners.strength(C, 0.25, 0.9))
    row1 = C.rowptr[1]:(C.rowptr[2] - 1)
    @test any(regular[row1])
    @test !any(weakened[row1])
    @test C.nzval == original
    @test AMGOptions(max_row_sum = 0.9).max_row_sum == 0.9
end

@testset "HMIS and Extended+i semantics" begin
    F = sparse([1, 1, 1, 2, 3], [1, 2, 3, 2, 3], [2.0, 1.0, 0.5, 1.0, 1.0], 3, 3)
    CF = csr_matrix(F)
    fallback_strength = KAPreconditioners.strength(CF, 0.5, 1.0)
    row1 = CF.rowptr[1]:(CF.rowptr[2] - 1)
    by_column = Dict(CF.colval[k] => fallback_strength[k] for k in row1)
    @test by_column[Int32(2)]
    @test !by_column[Int32(3)] # strict `>` at exactly theta * max

    # A one-dimensional graph has enough ties to distinguish the RS+PMIS
    # hybrid from the old descending-degree greedy approximation.
    A = spdiagm(-1 => fill(-1.0, 11), 0 => fill(2.0, 12), 1 => fill(-1.0, 11))
    C = csr_matrix(A)
    strong = KAPreconditioners.strength(C, 0.5, 1.0)
    cf1, cmap1, nc1 = KAPreconditioners.cf_split(C, strong, HMIS(0.5))
    cf2, cmap2, nc2 = KAPreconditioners.cf_split(C, strong, HMIS(0.5))
    @test cf1 == cf2
    @test cmap1 == cmap2
    @test nc1 == nc2 == count(==(1), cf1)
    @test all(eachindex(cf1)) do i
        if cf1[i] == 1
            cmap1[i] > 0
        else
            cmap1[i] == 0
        end
    end

    # Dependency weakening must produce an empty interpolation row, rather
    # than the previous arbitrary connection to coarse column one.
    W = sparse([1, 1, 2, 2], [1, 2, 1, 2], [2.0, -0.1, -1.0, 2.0], 2, 2)
    CW = csr_matrix(W)
    weak = KAPreconditioners.strength(CW, 0.25, 0.9)
    P = KAPreconditioners.build_prolongation(
        CW, Int8[-1, 1], Int32[0, 1], 1, weak,
        ExtendedIInterpolation(0.0, 4, 2, true)
    )
    @test P.rowptr[1] == P.rowptr[2]
    @test P.rowptr[3] - P.rowptr[2] == 1
end

@testset "KernelAbstractions CPU hierarchy" begin
    A = poisson_2d(10)
    C = csr_matrix(A)
    backend = KernelAbstractions.CPU()
    D = csr_matrix(A; backend = backend)
    @test D.rowptr isa Array
    @test Matrix(KAPreconditioners.sparse_matrix(D)) ≈ Matrix(A)
    H = setup_amg(D, AMGOptions(coarse_size = 10))
    @test H.levels[1].A.nzval isa Array
    @test all(level -> level.A.nzval isa Array, H.levels)
    coarse_solver = H.levels[end].coarse_solver
    @test coarse_solver isa KAPreconditioners.CoarseLUState
    b = ones(size(A, 1))
    x = zeros(size(A, 1))
    for _ in 1:4
        cycle!(x, H, b)
    end
    @test norm(ones(size(A, 1)) - A * Array(x)) < norm(ones(size(A, 1)))

    D2 = csr_matrix(
        copy(D.rowptr), copy(D.colval), 1.2 .* D.nzval,
        size(D, 1), size(D, 2); backend = backend
    )
    ids = map(level -> objectid(level.A.nzval), H.levels)
    resetup_amg!(H, D2, :sparsity)
    @test ids == map(level -> objectid(level.A.nzval), H.levels)
    @test H.levels[end].coarse_solver === coarse_solver

    DB = csr_matrix(
        copy(D.rowptr), copy(D.colval),
        D.nzval .* Array(
            [
                if isodd(i)
                    0.8
                else
                    1.3
                end for i in eachindex(D.nzval)
            ]
        ),
        size(D, 1), size(D, 2); backend = backend
    )
    level1_ids = (
        objectid(H.levels[1].A.rowptr), objectid(H.levels[1].A.colval),
        objectid(H.levels[1].A.nzval),
    )
    resetup_amg!(H, DB, :memory)
    test_galerkin(H)
    @test H.levels[end].coarse_solver isa KAPreconditioners.CoarseLUState
    @test level1_ids == (
        objectid(H.levels[1].A.rowptr), objectid(H.levels[1].A.colval),
        objectid(H.levels[1].A.nzval),
    )
    resetup_amg!(H, D, :memory)
    test_galerkin(H)
    @test length(H.levels) >= 3
    kept_ids = [level_memory_ids(level) for level in H.levels[1:2]]
    resetup_amg!(H, DB, :partial_sparsity; n_levels_partial_keep = 2)
    @test kept_ids == [level_memory_ids(level) for level in H.levels[1:2]]
    test_galerkin(H)
    resetup_amg!(H, D, :partial_operators; n_levels_partial_keep = 2)
    test_galerkin(H)

    # Exercise every method-specific interpolation reset on backend arrays.
    for coarsening in (RugeStuben(), Aggregation())
        method_options = AMGOptions(coarsening = coarsening, coarse_size = 10)
        method_hierarchy = setup_amg(D, method_options)
        resetup_amg!(method_hierarchy, D2, :sparsity)
        method_x = zeros(size(A, 1))
        cycle!(method_x, method_hierarchy, b)
        @test all(isfinite, Array(method_x))
        test_galerkin(method_hierarchy)
    end
end

@testset "standalone ILU smoothers" begin
    A = poisson_2d(5)
    C = csr_matrix(A)
    b = ones(size(A, 1))

    for config in (ILU0(), DILU())
        state = setup_smoother(C, config)
        @test Any ∉ fieldtypes(typeof(state))
        @test size(state) == size(A)
        @test eltype(state) == Float64

        x = zeros(size(A, 1))
        KAPreconditioners.apply!(x, state, b)
        @test norm(b - A * x) < norm(b)
        @test state \ b ≈ x
        product = similar(x)
        mul!(product, state, b)
        @test product ≈ x

        fill!(x, 0.25)
        initial_residual = norm(b - A * x)
        smooth!(x, state, C, b; steps = 2)
        @test norm(b - A * x) < initial_residual

        factor_id = if state isa KAPreconditioners.ILU0State
            objectid(state.factors)
        else
            objectid(state.values)
        end
        diagonal_id = objectid(state.inverse_diagonal)
        factor_rows_id = objectid(state.factor_rows)
        upper_rows_id = objectid(state.upper_rows)

        B = copy(A)
        nonzeros(B) .*= 1.3
        D = csr_matrix(B)
        @test setup_smoother(D, config; reuse = state) === state
        @test objectid(state.inverse_diagonal) == diagonal_id
        @test objectid(state.factor_rows) == factor_rows_id
        @test objectid(state.upper_rows) == upper_rows_id
        if state isa KAPreconditioners.ILU0State
            @test objectid(state.factors) == factor_id
        else
            @test objectid(state.values) == factor_id
        end

        changed_pattern = csr_matrix(spdiagm(0 => fill(2.0, size(A, 1))))
        @test_throws ArgumentError update_smoother!(state, changed_pattern)
    end

    for config in (ILU0(), DILU())
        H = setup_amg(A, AMGOptions(smoother = config, coarse_size = 8))
        x = zeros(size(A, 1))
        cycle!(x, H, b)
        @test norm(b - A * x) < norm(b)
    end
end

@testset "ILU smoothers on KernelAbstractions arrays" begin
    A = poisson_2d(5)
    backend = KernelAbstractions.CPU()
    C = csr_matrix(A; backend = backend)
    b = ones(size(A, 1))

    for config in (ILU0(), DILU())
        state = setup_smoother(C, config)
        @test Any ∉ fieldtypes(typeof(state))
        x = zeros(size(A, 1))
        KAPreconditioners.apply!(x, state, b)
        @test norm(ones(size(A, 1)) - A * Array(x)) < norm(ones(size(A, 1)))

        host_state = setup_smoother(csr_matrix(A), config)
        host_x = zeros(size(A, 1))
        KAPreconditioners.apply!(host_x, host_state, ones(size(A, 1)))
        @test Array(state.inverse_diagonal) ≈ host_state.inverse_diagonal
        @test Array(x) ≈ host_x

        fill!(x, 0.25)
        initial_residual = norm(ones(size(A, 1)) - A * Array(x))
        smooth!(x, state, C, b; steps = 2)
        @test norm(ones(size(A, 1)) - A * Array(x)) < initial_residual
    end
end

@testset "fused ILU post-smoothing" begin
    A = poisson_2d(5)
    initial = fill(0.25, size(A, 1))
    rhs = ones(size(A, 1))
    let backend = CPU()
        C = csr_matrix(A; backend = backend)
        b = rhs
        for config in (ILU0(2), DILU(2))
            state = setup_smoother(C, config)
            reference = copy(initial)
            fused = copy(reference)
            smooth!(reference, state, C, b; steps = 2)
            KAPreconditioners.smooth_result!(fused, C, b, state, 2)
            @test Array(fused) ≈ Array(reference)
        end
    end
end

@testset "DILU recurrence and scale invariance" begin
    A = sparse([4.0 1.0 0.0; 2.0 5.0 3.0; 0.0 4.0 6.0])
    d1 = inv(A[1, 1])
    d2 = inv(A[2, 2] - A[2, 1] * d1 * A[1, 2])
    d3 = inv(A[3, 3] - A[3, 2] * d2 * A[2, 3])
    expected_diagonal = [d1, d2, d3]
    rhs = [1.0, -2.0, 4.0]

    y1 = d1 * rhs[1]
    y2 = d2 * (rhs[2] - A[2, 1] * y1)
    y3 = d3 * (rhs[3] - A[3, 2] * y2)
    z3 = y3
    z2 = y2 - d2 * A[2, 3] * z3
    z1 = y1 - d1 * A[1, 2] * z2
    expected = [z1, z2, z3]

    let backend = CPU()
        C = csr_matrix(A; backend = backend)
        state = setup_smoother(C, DILU())
        backend_rhs = rhs
        result = similar(backend_rhs)
        KAPreconditioners.apply!(result, state, backend_rhs)
        @test Array(state.inverse_diagonal) ≈ expected_diagonal
        @test Array(result) ≈ expected
    end

    # Multiplying A by a scalar must divide both D^-1 and the action of the
    # preconditioner by that scalar. In particular, small but nonsingular SI
    # coefficients must not be replaced by an absolute pivot threshold.
    scale = 1.0e-12
    state = setup_smoother(csr_matrix(A), DILU())
    scaled_state = setup_smoother(csr_matrix(scale * A), DILU())
    result = state \ rhs
    scaled_result = scaled_state \ rhs
    @test scaled_state.inverse_diagonal ≈ state.inverse_diagonal / scale
    @test scaled_result ≈ result / scale
end

@testset "static block smoothers" begin
    Block = SMatrix{2, 2, Float64, 4}
    BlockVector = SVector{2, Float64}
    diagonal = Block(4.0, 0.1, 0.2, 3.0)
    lower = Block(-1.0, 0.0, 0.1, -0.6)
    upper = Block(-0.8, -0.1, 0.0, -0.5)
    n = 8
    rows = vcat(collect(1:n), collect(2:n), collect(1:(n - 1)))
    columns = vcat(collect(1:n), collect(1:(n - 1)), collect(2:n))
    values = vcat(fill(diagonal, n), fill(lower, n - 1), fill(upper, n - 1))
    A = sparse(rows, columns, values, n, n)
    C = csr_matrix(A)
    b = [BlockVector(1.0 + 0.1 * i, -0.5 + 0.05 * i) for i in 1:n]

    for config in (SPAI0(), ILU0(), DILU())
        state = setup_smoother(C, config)
        x = fill(zero(BlockVector), n)
        KAPreconditioners.apply!(x, state, b)
        @test norm(b - A * x) < norm(b)

        fill!(x, BlockVector(0.2, -0.1))
        initial_residual = norm(b - A * x)
        smooth!(x, state, C, b; steps = 2)
        @test norm(b - A * x) < initial_residual
    end

    backend = KernelAbstractions.CPU()
    D = csr_matrix(A; backend = backend)
    device_b = copy(b)
    for config in (ILU0(), DILU())
        state = setup_smoother(D, config)
        x = fill(zero(BlockVector), n)
        KAPreconditioners.apply!(x, state, device_b)
        @test norm(b - A * Array(x)) < norm(b)

        host_state = setup_smoother(C, config)
        host_x = fill(zero(BlockVector), n)
        KAPreconditioners.apply!(host_x, host_state, b)
        @test Array(state.inverse_diagonal) ≈ host_state.inverse_diagonal
        @test Array(x) ≈ host_x
    end
end


@testset "KA ILU0 matches serial StaticCSR" begin
    function compare_ilu(A, b)
        matrix = csr_matrix(A; index_type = Int)
        smoother = setup_smoother(matrix, ILU0())
        ka_result = similar(b)
        KAPreconditioners.apply!(ka_result, smoother, b)

        serial_factor = Jutul.ilu0_csr(matrix)
        serial_result = similar(b)
        ldiv!(serial_result, serial_factor, b)
        @test ka_result ≈ serial_result rtol = 1.0e-12 atol = 1.0e-12
        return serial_result
    end

    scalar_matrix = poisson_2d(5)
    compare_ilu(scalar_matrix, ones(size(scalar_matrix, 1)))

    Block = SMatrix{2, 2, Float64, 4}
    BlockVector = SVector{2, Float64}
    diagonal = Block(4.0, 0.1, 0.2, 3.0)
    off_diagonal = Block(-0.8, -0.1, 0.0, -0.5)
    n = 8
    rows = vcat(1:n, 2:n, 1:(n - 1))
    columns = vcat(1:n, 1:(n - 1), 2:n)
    values = vcat(fill(diagonal, n), fill(off_diagonal, 2 * n - 2))
    block_matrix = sparse(rows, columns, values, n, n)
    rhs = [BlockVector(1.0 + 0.1 * i, -0.5 + 0.05 * i) for i in 1:n]
    block_reference = compare_ilu(block_matrix, rhs)

    flat_rhs = reinterpret(Float64, rhs)
    wrapped_smoother = KASmootherPreconditioner(:ilu0)
    Jutul.update_preconditioner!(
        wrapped_smoother, csr_matrix(block_matrix; index_type = Int),
        flat_rhs, DefaultContext(), nothing
    )
    @test Jutul.operator_nrows(wrapped_smoother) == length(flat_rhs)
    flat_result = similar(flat_rhs)
    Jutul.apply!(flat_result, wrapped_smoother, flat_rhs)
    @test isapprox(
        reinterpret(BlockVector, flat_result), block_reference;
        rtol = 1.0e-12, atol = 1.0e-12
    )

    device_matrix = csr_matrix(block_matrix; backend = KernelAbstractions.CPU())
    device_rhs = copy(flat_rhs)
    device_result = similar(device_rhs)
    device_smoother = KASmootherPreconditioner(:ilu0)
    Jutul.update_preconditioner!(
        device_smoother, device_matrix,
        device_rhs, KernelAbstractionsContext(KernelAbstractions.CPU()), nothing
    )
    Jutul.apply!(device_result, device_smoother, device_rhs)
    @test isapprox(
        reinterpret(BlockVector, Array(device_result)),
        block_reference; rtol = 1.0e-12, atol = 1.0e-12
    )
end
