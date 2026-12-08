using Test, LinearAlgebra, SparseArrays
using Jutul.LevenbergMarquardt: levenberg_marquardt, box_lm, unit_box_lm

@testset "Levenberg–Marquardt" begin
    @testset "Unconstrained nonlinear least squares" begin
        rosenbrock(x) = ([10 * (x[2] - x[1]^2), 1 - x[1]], [-20x[1] 10; -1 0])
        x0 = [-1.2, 1.0]
        for strategy in (:simple, :trust_region)
            v, x, history = levenberg_marquardt(
                x0, rosenbrock; update_strategy = strategy, max_it = 100,
                obj_tol = 1.0e-14, print = 0
            )
            @test x ≈ [1.0, 1.0] atol = 1.0e-6
            @test v ≈ sum(abs2, first(rosenbrock(x)))
            @test v == history.val[end]
            @test x == history.u[end]
            @test x0 == history.u[1] == [-1.2, 1.0]
            @test all(<(0), diff(history.val))
        end
    end

    @testset "Box constraints" begin
        A = [1.0 1.0; 1.0 2.0; 0.0 1.0]
        seen = Vector{Float64}[]
        f(x) = (push!(seen, copy(x)); (A * (x - [2.0, 0.0]), A))
        for strategy in (:simple, :trust_region)
            empty!(seen)
            v, x, history = unit_box_lm(
                [0.0, 0.0], f; update_strategy = strategy, scaled_damping = true, print = 0
            )
            @test x ≈ [1.0, 0.5] atol = 1.0e-6
            @test v ≈ 0.5
            @test all(u -> all(0 .<= u .<= 1), seen)
            @test history.pg[end] <= 1.0e-6
        end

        lb, ub = [-Inf, -2.0, 0.0], [1.0, Inf, 0.0]
        A_sparse = sparse(I, 3, 3)
        linear(x) = (x - [3.0, -4.0, 5.0], A_sparse)
        v, x, history = box_lm(zeros(3), linear, lb, ub; print = 0)
        @test x == [1.0, -2.0, 0.0]
        @test v == 33.0
        @test history.pg[end] == 0.0
        @test_throws ArgumentError unit_box_lm([1.1, 0.0], f; print = 0)
        @test_throws DimensionMismatch box_lm(zeros(3), linear, [0.0, 0.0], 1; print = 0)

        # Simple clipping spoils descent when only the second component is capped.
        J = [1.0 0.9; 0.0 sqrt(0.19)]
        r = J' \ [-1.0, -2.0]
        coupled(x) = (r + J * x, J)
        upper = [Inf, 0.01]
        _, x, history = levenberg_marquardt(zeros(2), coupled; upper = upper, print = 0)
        @test x ≈ [0.991, 0.01] atol = 1.0e-6
        @test history.pg[end] <= 1.0e-6

        # Callback inputs stay within bounds when the initial guess has lower precision.
        scalar(x) = (x .- 1, ones(1, 1))
        _, x, history = box_lm([0.1f0], scalar, 0, 0.2; print = 0)
        @test x == [0.2]
        @test all(u -> only(u) <= 0.2, history.u)
    end

    @testset "Rejected trials and evaluation limits" begin
        r = zeros(1)
        J = zeros(1, 1)
        function residual(x)
            r[1] = x[1] > 1.5 ? NaN : x[1]^2 - 1
            J[1, 1] = 2x[1]
            return r, J
        end
        x0 = [0.2]
        for strategy in (:simple, :trust_region)
            v, x, history = levenberg_marquardt(
                x0, residual; update_strategy = strategy, obj_tol = 1.0e-14, print = 0
            )
            @test x ≈ [1.0] atol = 1.0e-6
            @test v <= 1.0e-12
            @test history.n_it[2] > 1
            @test history.n_fun_evals == sum(history.n_it)
        end

        v, x, history = levenberg_marquardt(x0, residual; max_fun_evals = 2, print = 0)
        @test x == x0
        @test v ≈ 0.96^2
        @test history.u == [x0]
        @test history.n_fun_evals == 2
        @test history.status == :max_fun_evals

        _, _, history = levenberg_marquardt(x0, residual; max_it = 0, print = 0)
        @test history.n_fun_evals == 1
        @test history.status == :max_it
    end
end
