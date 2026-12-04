using Jutul, Test, KernelAbstractions, LinearAlgebra

struct FailingBatchedSolve end

function Jutul.solve_and_update!(::Nothing, ::FailingBatchedSolve, dt; kwarg...)
    return Jutul.threaded_loop(Threads.nthreads(), :batch) do i
        if i == Threads.nthreads()
            error("Batched solve failed")
        end
    end
end

@testset "Batch recovery after a caught solve exception" begin
    ids = zeros(Int, 4096)
    config = Dict{Symbol, Any}(
        :linear_solver => nothing,
        :safe_mode => true,
        :failure_cuts_timestep => true,
        :info_level => -1,
    )
    report = Dict{Symbol, Any}()
    Jutul.perform_step_solve_impl!(
        report, nothing, FailingBatchedSolve(), config,
        1.0, 1, nothing, 1.0, Jutul.default_executor()
    )
    @test report[:failure_exception] isa Exception
    @test occursin("Batched solve failed", sprint(showerror, report[:failure_exception]))

    # A failed dispatch releases the team for the next parallel region.
    Jutul.batch_ranges(length(ids)) do lo, hi
        ids[lo:hi] .= lo
    end
    @test all(>(0), ids)
    @test length(unique(ids)) == min(length(ids), Threads.nthreads())
end

@testset "Threading with contexts" begin
    ctx_def = DefaultContext()
    ctx_csr = ParallelCSRContext(thread_type = :threads)
    ctx_csr_batch = ParallelCSRContext(thread_type = :batch)
    ctx_csr_serial = ParallelCSRContext(thread_type = :serial)
    ctx_csr_static = ParallelCSRContext(thread_type = :threads_static)

    function test_context(ctx)
        N = 1000
        v1 = zeros(N)
        function test_inner(i)
            v1[i] = i
        end
        Jutul.threaded_loop(test_inner, N, ctx)
        @test v1 == collect(1:N)

        v2 = zeros(N)
        function test_inner_minbatch(i)
            v2[i] = i
        end
        Jutul.threaded_loop_minbatch(test_inner_minbatch, N, ctx)
        @test v2 == collect(1:N)
    end

    for ctx in (ctx_def, ctx_csr, ctx_csr_batch, ctx_csr_serial, ctx_csr_static)
        test_context(ctx)
    end
end

@testset "CPU batches and context worker limits" begin
    available = Threads.nthreads(:default)
    for workers in unique([1, min(2, available), available])
        for kind in (:threads, :threads_static, :batch)
            ctx = ParallelCSRContext(workers; minbatch = 64, thread_type = kind)
            ids = zeros(Int, 4096)
            Jutul.threaded_loop_minbatch(i -> (ids[i] = Threads.threadid()), length(ids), ctx)
            used = length(unique(ids))
            @test kind == :threads_static ? used == workers : 1 <= used <= workers
            @test all(>(0), ids)
            @test isnothing(Jutul.threaded_loop_minbatch(identity, 0, ctx))
            # threaded_loop with a context follows the same batching: large loops
            # use the workers, loops below minbatch stay on the calling thread
            fill!(ids, 0)
            Jutul.threaded_loop(i -> (ids[i] = Threads.threadid()), length(ids), ctx)
            used = length(unique(ids))
            @test kind == :threads_static ? used == workers : 1 <= used <= workers
            @test all(>(0), ids)
            small = zeros(Int, 32)
            Jutul.threaded_loop(i -> (small[i] = Threads.threadid()), length(small), ctx)
            @test all(==(Threads.threadid()), small)
            @test isnothing(Jutul.threaded_loop(identity, 0, ctx))
        end
        ctx = KernelAbstractionsContext(CPU(); nthreads = workers, minbatch = 64)
        ids = zeros(Int, 4096)
        Jutul.threaded_loop_minbatch(i -> (ids[i] = Threads.threadid()), length(ids), ctx)
        @test 1 <= length(unique(ids)) <= workers
        @test all(>(0), ids)
        @test Jutul.nthreads(adjoint(ctx)) == workers
        mixed = KernelAbstractionsContext(CPU(); nthreads = workers, linear_float_type = Float32)
        @test Jutul.nthreads(Jutul.linear_solver_context(mixed)) == workers
        small = zeros(Int, 32)
        Jutul.threaded_loop(i -> (small[i] = Threads.threadid()), length(small), ctx)
        @test all(==(Threads.threadid()), small)
    end
end

@testset "ThreadTeams batch ranges" begin
    for (n, minbatch, limit) in ((0, 4, 3), (7, 4, 3), (8, 4, 3), (17, 4, 3))
        blocks = zeros(Int, n)
        Jutul.batch_ranges(n; minbatch = minbatch, max_workers = limit) do lo, hi
            blocks[lo:hi] .= lo
        end
        @test all(>(0), blocks)
        expected = n == 0 ? 0 : clamp(n ÷ minbatch, 1, min(limit, Threads.nthreads()))
        @test length(unique(blocks)) == expected
    end
    values = zeros(Int, 9)
    Jutul.batch_for(3:7) do i
        values[i] += 1
    end
    @test values == [0, 0, 1, 1, 1, 1, 1, 0, 0]
    Jutul.with_serial_batches() do
        # Outer task schedulers (e.g. NLDD) can suppress nested parallelism.
        blocks = fetch(
            Threads.@spawn begin
                starts = zeros(Int, 100)
                Jutul.batch_ranges(100) do lo, hi
                    starts[lo:hi] .= lo
                end
                starts
            end
        )
        @test all(==(1), blocks)
    end
end

@testset "Overlapping Schur block contributions" begin
    n = 32
    x = [1.0, 2.0]
    C = [reshape([1.0, 2.0], 2, 1) for _ in 1:n]
    D = [reshape([1.0, 1.0], 1, 2) for _ in 1:n]
    E = [Diagonal([2.0]) for _ in 1:n]
    buffers = [(zeros(1), zeros(1)) for _ in 1:(n + 1)]
    res = ones(2)
    Jutul.schur_mul_internal!(res, res, buffers, nothing, C, D, E, x, x, 1.0, true)
    @test res == [1 - 1.5n, 1 - 3n]
end
