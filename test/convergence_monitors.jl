using Jutul, Test, Random
import Jutul.ConvergenceMonitors as CM

# Mock nonlinear iteration report with two measures (tolerance 1)
mock_errors(r) = [
    Dict(
        :name => :eq,
        :criterions => (; norm = (errors = r, names = ["a", "b"])),
        :tolerances => Dict(:norm => 1.0),
    ),
]

# Run the cutting criterion on a sequence of residuals (one vector per
# iteration) until it cuts, returning the iteration of the cut (or nothing) and
# the step reports
function run_cutting_criterion(cc, residuals; info_level = -1, max_iter = 10)
    cfg = Dict{Symbol, Any}(:info_level => info_level)
    reports = Dict{Symbol, Any}[]
    for (it, r) in enumerate(residuals)
        push!(reports, Dict{Symbol, Any}(:errors => mock_errors(r)))
        _, cut = Jutul.cutting_criterion(cc, nothing, 1.0, nothing, it, max_iter, cfg, nothing, reports, 1.0)
        cut && return it, reports
    end
    return nothing, reports
end

@testset "ConvergenceMonitors" begin
    @testset "contraction factor" begin
        # Geometric series δₖ = θᵏ⁻¹δ₁ is recovered exactly
        δ = [1.0e4 1.0e2; 1.0e3 1.0e1; 1.0e2 1.0e0]
        θ, N, θt = CM.compute_contraction_factor(δ, 2)
        @test θ ≈ [0.1, 0.1]
        @test N ≈ [3.0, 1.0]
        @test θt ≈ [10.0^(-1.5), 10.0^(-0.5)]
        # Iterations left are undefined (Inf) without contraction or if the
        # previous iterate has converged
        _, N, _ = CM.compute_contraction_factor([1.0e2 1.0 5.0; 2.0e2 1.0 5.0], 2)
        @test all(isinf, N)
        # Oscillation requires a strict local extremum in the middle iterate
        @test CM.oscillation([3.0 3.0; 1.0 4.0; 2.0 5.0]) == [true, false]
        @test CM.oscillation([3.0 3.0; 1.0 4.0]) == [false, false]
    end
    @testset "oscillation order and tolerance" begin
        D = [3.0 3.0 2.0; 1.0 4.0 2.5; 2.0 5.0 2.0; 4.0 4.0 2.0]
        # The last three iterates are taken oldest first, and the check is
        # symmetric in time
        @test CM.oscillation(D) == CM.oscillation(D[2, :], D[3, :], D[4, :])
        @test CM.oscillation(D) == CM.oscillation(D[4, :], D[3, :], D[2, :])
        @test CM.oscillation(D) == [false, true, false]
        # The tolerance is absolute, with a default of 1e-6
        @test CM.oscillation(D[1:3, :]) == [true, false, true]
        @test CM.oscillation(D[1:3, :], 0.75) == [true, false, false]
        @test CM.ConvergenceMonitorCuttingCriterion().oscillation_tol == 1.0e-6
        h = [1.0e3 50.0; 40.0 60.0; 50.0 1.0; 20.0 1.0]
        @test CM.analyze_convergence(h)[:status] == CM.analyze_convergence(h; oscillation_tol = 1.0e-6)[:status]
        @test CM.analyze_convergence(h; oscillation_tol = 20.0)[:oscillation][3, 1] == false
        @test CM.analyze_convergence(h)[:oscillation][3, 1] == true
    end
    @testset "classification and violations" begin
        # θt = 0.5: good, ok, bad, converged, and oscillating good -> ok
        θ = [0.4, 0.7, 0.995, 2.0, 0.4]
        osc = [false, false, false, false, true]
        d = [2.0, 2.0, 2.0, 1.0, 2.0]
        s = CM.classify_iterate(d, θ, fill(0.5, 5), 0.99, 0.1; oscillation = osc)
        @test s == [1, 0, -1, 1, 0]
        # Too many estimated iterations left downgrades ok to bad
        s = CM.classify_iterate(d, θ, fill(0.5, 5), 0.99, 0.1; N_left = (fill(10.0, 5), 5))
        @test s[2] == -1
        @test CM.count_violations([-1 1; -1 -1; 1 -1]) == [1 0; 2 1; 1 2]
        @test CM.count_violations([-1 1; -1 -1; 1 1]; strategy = :global) == [1, 2, 1]
        @test_throws ErrorException CM.update_violation_count!([0], [1]; strategy = :foo)
    end
    @testset "converged measures are never downgraded" begin
        # Converged, ok contraction, oscillating and too many iterations left
        @test CM.classify_iterate([1.0], [0.7], [0.5], 0.99, 0.1; oscillation = [true], N_left = ([100.0], 5)) == [1]
        @test CM.classify_iterate([1.0], [5.0], [0.5], 0.99, 0.1) == [1]
        # Per-measure history that previously classified the final, converged
        # iterate as bad with memory 3 (oscillation and iterations-left
        # downgrades)
        h = reshape([1.97, 2522.87, 20.93, 173.48, 26.01, 18.4, 364.5, 1.0], :, 1)
        cm = CM.analyze_convergence(h; memory = 3)
        @test cm[:oscillation][end, 1]
        @test cm[:status][end, 1] == 1
        # Converged measures are good from the second iterate on
        rng = MersenneTwister(1)
        for _ in 1:200
            h = max.(exp.(cumsum(randn(rng, 10, 3) .* 2 .- 1, dims = 1) .+ 4), 1.0)
            for memory in 1:3
                s = CM.analyze_convergence(h; memory = memory)[:status]
                @test all(s[2:end, :][h[2:end, :] .<= 1.0] .== 1)
            end
        end
    end
    @testset "iteration target" begin
        # N_target = max(N - j + 1, buffer) for zero-based iterate index j
        @test [CM.target_iterations_left(8, j, 2) for j in 1:10] == [max(9 - j, 2) for j in 1:10]
        # analyze_step uses it for the target contraction factor from j - 1,
        # with the default buffer shared by all entry points
        @test CM.ConvergenceMonitorCuttingCriterion().iteration_buffer == CM.DEFAULT_ITERATION_BUFFER == 2
        δ = reshape(10.0 .^ (12:-1:1), :, 1)
        cm = CM.analyze_convergence(δ; target_its = 8)
        for j in 1:10
            _, _, θt = CM.analyze_step(δ[1:(j + 1), :], 1, 8, 2, 0.1, 0.9, Inf)
            @test θt[1] ≈ δ[j, 1]^(-1 / max(9 - j, 2))
            @test cm[:contraction_factor_target][j + 1, 1] ≈ θt[1]
        end
        @test isnan(cm[:contraction_factor][1])
        # The iteration margin has been removed
        @test_throws MethodError CM.analyze_convergence(δ; iteration_margin = 2)
        @test_throws Exception CM.ConvergenceMonitorCuttingCriterion(; iteration_margin = 2)
    end
    @testset "iterations left are equivalent to the unguarded formula" begin
        # N is only used for ok measures, which with distances ≥ 1 and
        # θ_slow < 1 have θ < 1 and δ_prev > 1
        rng = MersenneTwister(2)
        for _ in 1:500
            n, m = rand(rng, 2:4), 4
            δ = max.(exp.(cumsum(randn(rng, n, m) .* 2, dims = 1) .+ 3), 1.0)
            θ, N, θt = CM.compute_contraction_factor(δ, rand(rng, 2:8))
            N_old = -log.(δ[end - 1, :]) ./ log.(θ)
            θs, Nmax = rand(rng, (0.5, 0.9, 0.99)), rand(rng, (2, 8, 16))
            osc = rand(rng, Bool, m)
            @test CM.classify_iterate(δ[end, :], θ, θt, θs, 0.1; oscillation = osc, N_left = (N, Nmax)) ==
                CM.classify_iterate(δ[end, :], θ, θt, θs, 0.1; oscillation = osc, N_left = (N_old, Nmax))
        end
    end
    @testset "distance and pooling" begin
        d, names = CM.compute_distance(mock_errors([10.0, 0.5]))
        @test sort(names) == ["eq.a.norm", "eq.b.norm"]
        @test sort(d) == [1.0, 10.0]
        d, names = CM.compute_distance(mock_errors([10.0, 4.0]); pools = :all)
        @test d == [10.0] && names == ["AllMeasures"]
        d, = CM.compute_distance(mock_errors([10.0, 4.0]); pools = :all, pooling_norm = 1)
        @test d == [13.0]
    end
    @testset "distances below one are rejected" begin
        # Custom distance functions must not return distances below one
        @test_throws ArgumentError CM.compute_distance(mock_errors([10.0, 0.5]); distance_function = identity)
        @test_throws "got 0.5" CM.compute_distance(mock_errors([10.0, 0.5]); distance_function = identity)
        @test_throws ArgumentError CM.compute_distance(mock_errors([10.0]); distance_function = v -> 0.0)
        @test_throws ArgumentError CM.analyze_convergence([2.0 1.0; 1.5 0.9])
        # Distances of exactly one and non-finite distances are accepted
        @test CM.check_distances([1.0, 2.0, Inf, NaN]) === nothing
        cm = CM.analyze_convergence(reshape([10.0, Inf], :, 1))
        @test cm[:status][2] == -1
        cm = CM.analyze_convergence(reshape([10.0, NaN], :, 1))
        @test cm[:status][2] == 0
    end
    @testset "cutting criterion" begin
        # Setup from the timestep selector, or the default target
        cfg = Dict{Symbol, Any}(:timestep_selectors => [IterationTimestepSelector(6)])
        cc = CM.set_convergence_monitor_cutting_criterion!(cfg; max_nonlinear_iterations = 20)[:cutting_criterion]
        @test cc.iteration_target == 6 && cfg[:max_nonlinear_iterations] == 20
        @test cc.max_iterations_left == 12
        cfg = Dict{Symbol, Any}(:timestep_selectors => [])
        @test CM.set_convergence_monitor_cutting_criterion!(cfg)[:cutting_criterion].iteration_target == 8
        @test CM.convergence_monitor_arguments((target_its = 6, theta_slow = 0.95, theta_fast = 0.2, memory = 2)) ==
            (iteration_target = 6, slow = 0.95, fast = 0.2, memory = 2)
        # Stagnating iterates are cut after num_violations_cut + 1 violations
        stagnating = [[r, r] for r in (1.0e3, 9.0e2, 8.0e2, 7.0e2, 6.0e2)]
        cc = CM.ConvergenceMonitorCuttingCriterion(iteration_target = 6, num_violations_cut = 1)
        cut, reports = run_cutting_criterion(cc, stagnating)
        @test cut == 3
        @test all(cc.history[:status][2:3, :] .== -1)
        @test cc.history[:num_violations][1:3, :] == [0 0; 1 1; 2 2]
        rep = reports[end][:convergence_monitor]
        @test rep[:status] == [-1, -1] && sort(collect(keys(rep))) ==
            [:contraction_factor, :contraction_factor_target, :distance, :names, :oscillation, :status]
        # Post-processing with the same settings reproduces the cutting criterion
        cm = CM.analyze_convergence(cc.history[:distance][1:3, :]; target_its = 6)
        @test cm[:status] == cc.history[:status][1:3, :]
        # The history is reset at the first iteration of a new ministep
        cut, _ = run_cutting_criterion(cc, stagnating)
        @test cut == 3
        # With the :sum strategy, the sum of the violations is compared to the limit
        cc = CM.ConvergenceMonitorCuttingCriterion(iteration_target = 6, num_violations_cut = 1, strategy = :sum)
        @test first(run_cutting_criterion(cc, stagnating)) == 2
        # With the :global strategy, all counters follow the worst measure
        mixed = [[r, f] for (r, f) in zip((1.0e3, 9.0e2, 8.0e2, 7.0e2), (1.0e3, 1.0e1, 1.0, 1.0))]
        cc = CM.ConvergenceMonitorCuttingCriterion(iteration_target = 6, num_violations_cut = 1, strategy = :global)
        @test first(run_cutting_criterion(cc, mixed)) == 3
        @test cc.history[:num_violations][2, :] == [1, 1]
        cc = CM.ConvergenceMonitorCuttingCriterion(iteration_target = 6, num_violations_cut = 1)
        @test first(run_cutting_criterion(cc, mixed)) == 3
        @test sort(cc.history[:num_violations][2, :]) == [0, 1]
        # Converging iterates are not cut
        converging = [[r, r] for r in (1.0e3, 1.0e2, 1.0e1, 1.0)]
        cc = CM.ConvergenceMonitorCuttingCriterion(iteration_target = 6)
        cut, _ = run_cutting_criterion(cc, converging)
        @test isnothing(cut) && all(cc.history[:status][2:4, :] .== 1)
        # Unknown strategies are rejected
        cc = CM.ConvergenceMonitorCuttingCriterion(strategy = :foo)
        @test_throws ErrorException run_cutting_criterion(cc, stagnating)
        # Printing of the convergence status for all strategies and statuses
        oscillating = [[r, r] for r in (1.0e3, 1.0e2, 1.0e3, 1.0e1, 1.0e1, 1.0)]
        for strategy in (:per_measure, :global, :sum), res in (stagnating, converging, oscillating)
            cc = CM.ConvergenceMonitorCuttingCriterion(iteration_target = 6, num_violations_cut = 10, strategy = strategy)
            redirect_stdout(devnull) do
                run_cutting_criterion(cc, res; info_level = 2)
            end
            @test cc.history[:status][1, :] == [0, 0]
        end
    end
    @testset "relaxation" begin
        cfg = Dict{Symbol, Any}(:timestep_selectors => [IterationTimestepSelector(6)], :info_level => -1)
        CM.set_convergence_monitor_relaxation!(cfg; convergence_monitor_args = (num_violations_cut = 1,), warmup_iterations = 1)
        cc, rel = cfg[:cutting_criterion], cfg[:relaxation]
        @test cc.iteration_target == 6 && cc.num_violations_cut == 1
        @test rel.dw_increase == rel.dw_decrease / 2
        # warmup_iterations must be at least one
        @test_throws ArgumentError CM.ConvergenceMonitorRelaxation(warmup_iterations = 0)
        @test CM.ConvergenceMonitorRelaxation(warmup_iterations = 1).warmup_iterations == 1
        # Monitor report with one measure: :good, :ok, :bad or :osc (oscillating)
        function monitor_report(c)
            status = c == :good ? 1 : c == :bad ? -1 : 0
            return Dict(:distance => [10.0], :status => [status], :oscillation => [c == :osc])
        end
        # Mimic the simulator: the solve of iteration n uses the current ω, the
        # relaxation is then selected from the reports so far, and the cutting
        # criterion finally adds the monitor report of iteration n
        function relaxation_sequence(rel, classifications)
            reports, ω, used = Dict{Symbol, Any}[], 1.0, Float64[]
            for c in classifications
                push!(used, ω)
                push!(reports, Dict{Symbol, Any}())
                ω = Jutul.select_nonlinear_relaxation_model(nothing, rel, reports, ω)
                reports[end][:convergence_monitor] = monitor_report(c)
            end
            return used, ω
        end
        rel = CM.ConvergenceMonitorRelaxation(dw = 0.2, warmup_iterations = 2)
        # The first warmup_iterations + 1 = 3 solves use ω = 1. The update after
        # iteration n uses the classification of iteration n - 1, so the
        # oscillation in iteration 1 is never used, the oscillation in
        # iteration 2 decreases ω after iteration 3, bad leaves it unchanged,
        # and good and ok increase it.
        used, ω = relaxation_sequence(rel, [:osc, :osc, :bad, :good, :ok, :good])
        @test used ≈ [1.0, 1.0, 1.0, 0.8, 0.8, 0.9]
        @test ω ≈ 1.0
        used, _ = relaxation_sequence(CM.ConvergenceMonitorRelaxation(dw = 0.2, warmup_iterations = 1), [:osc, :osc, :bad, :good])
        @test used ≈ [1.0, 1.0, 0.8, 0.6]
        # The relaxation factor is clamped to [w_min, w_max]
        used, _ = relaxation_sequence(CM.ConvergenceMonitorRelaxation(dw = 0.5, w_min = 0.3, warmup_iterations = 1), fill(:osc, 4))
        @test used ≈ [1.0, 1.0, 0.5, 0.3]
        # Oscillations in converged measures are ignored
        reports = [Dict{Symbol, Any}(:convergence_monitor => Dict(:distance => [1.0], :status => [1], :oscillation => [true])), Dict{Symbol, Any}()]
        @test Jutul.select_nonlinear_relaxation_model(nothing, rel, [Dict{Symbol, Any}(); reports], 0.5) ≈ 0.6
        # Informative error without monitor data
        err = try
            Jutul.select_nonlinear_relaxation_model(nothing, rel, fill(Dict{Symbol, Any}(), 3), 1.0)
        catch e
            e
        end
        @test err isa ErrorException && occursin("set_convergence_monitor_relaxation!", err.msg)
    end
    @testset "parameter optimization" begin
        function mock_ministep(r, success; solved = fill(true, length(r)))
            steps = [
                Dict{Symbol, Any}(:errors => mock_errors([x, x]), :converged => x <= 1, :solved => s)
                    for (x, s) in zip(r, solved)
            ]
            return Dict{Symbol, Any}(:steps => steps, :success => success)
        end
        reports = [
            Dict(:ministeps => [mock_ministep([1.0e3, 9.0e2, 8.0e2, 0.5], true; solved = [true, true, true, false])]),
            Dict(
                :ministeps => [
                    mock_ministep([1.0e3, 9.0e2, 8.0e2, 7.0e2, 6.0e2], false; solved = [true, true, true, true, false]),
                    mock_ministep([1.0e3, 9.0e2, 8.0e2], false),
                ]
            ),
        ]
        data = CM.convergence_monitor_data(reports)
        @test [d.outcome for d in data] == [:converged, :failed, :censored]
        first_data = CM.convergence_monitor_data(reports; ministeps = :first)
        @test [(d.step, d.ministep) for d in first_data] == [(1, 1), (2, 1)]
        # Replay cuts stagnating iterates at the same iteration as online
        @test CM.replay_cutting_criterion(data[2].distance, data[2].checked; target_its = 6, num_violations_cut = 1) == 3
        opt = CM.optimize_convergence_monitor(reports, (num_violations_cut = [1, 2],); target_its = 6)
        r1, r2 = opt.results[2], opt.results[1]
        @test (r1.wasted_iterations, r1.false_rejections, r1.true_rejections) == (9, 1, 2)
        @test (r2.wasted_iterations, r2.false_rejections, r2.missed_rejections) == (7, 0, 1)
        @test opt.best.parameters.num_violations_cut == 2 && length(opt.pareto) == 1
        @test opt.reference.wasted_iterations == 7
        @test CM.evaluate_convergence_monitor(data; censored = :exclude, target_its = 6).wasted_iterations == 4
        # Ensembles are handled by summing over the members
        ens = CM.optimize_convergence_monitor([reports, reports], (num_violations_cut = [1, 2],); target_its = 6)
        @test [d.member for d in ens.data] == [1, 1, 1, 2, 2, 2]
        @test (ens.best.wasted_iterations, ens.results[2].false_rejections) == (14, 2)
        # Optimal parameters can be set directly to the config
        opt = CM.optimize_convergence_monitor(
            reports, (num_violations_cut = [1, 2], theta_slow = [0.95]);
            target_its = 6, distance_function_args = (pools = :all,)
        )
        cfg = Dict{Symbol, Any}(:timestep_selectors => [IterationTimestepSelector(8)])
        cc = CM.set_convergence_monitor_cutting_criterion!(cfg, opt)[:cutting_criterion]
        @test (cc.num_violations_cut, cc.slow, cc.iteration_target) == (2, 0.95, 6)
        @test cc.distance_function_args == (pools = :all,)
        cc = CM.set_convergence_monitor_cutting_criterion!(cfg, opt.results[2]; fast = 0.2)[:cutting_criterion]
        @test (cc.num_violations_cut, cc.fast) == (1, 0.2)
        # The distance function can be optimized as well
        scaled = (distance_function = v -> max.(v ./ 1.0e3, 1.0),)
        opt = CM.optimize_convergence_monitor(
            reports, (num_violations_cut = [1], distance_function_args = [(pools = :all,), scaled]);
            target_its = 6
        )
        @test length(opt.results) == 2 && opt.best.parameters.distance_function_args === scaled
        @test (opt.best.wasted_iterations, opt.best.false_rejections) == (7, 0)
        @test (opt.results[2].wasted_iterations, opt.results[2].false_rejections) == (9, 1)
        @test opt.distance_function_args === scaled && all(d -> maximum(d.distance) == 1.0, opt.data)
        cc = CM.set_convergence_monitor_cutting_criterion!(cfg, opt)[:cutting_criterion]
        @test cc.distance_function_args === scaled
    end
end
