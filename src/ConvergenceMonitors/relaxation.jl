struct ConvergenceMonitorRelaxation <: Jutul.NonLinearRelaxation
    w_min::Float64
    w_max::Float64
    dw_decrease::Float64
    dw_increase::Float64
    warmup_iterations::Int
end

"""
    ConvergenceMonitorRelaxation(; w_min = 0.1, dw = 0.2, dw_increase = nothing, dw_decrease = nothing, w_max = 1.0, warmup_iterations = 4)

Relaxation strategy based on convergence monitoring. Requires that the
simulation has been configured with a `ConvergenceMonitorCuttingCriterion` so
that the convergence status is available in the reports (as done by
`set_convergence_monitor_relaxation!`). The relaxation factor is kept in
`[w_min, w_max]`, decreased by `dw_decrease` (default `dw`) and increased by
`dw_increase` (default `dw/2`).

The relaxation factor is selected after each nonlinear iteration, for the
linear solve of the next iteration, but before the cutting criterion has
classified the current iteration. The update after iteration `n` therefore
uses the classification from iteration `n - 1`, and the relaxation factor is
only updated after iterations `n > warmup_iterations`. Consequently, the solves
of the first `warmup_iterations + 1` iterations of each ministep use the
initial relaxation factor of the ministep (one by default). `warmup_iterations` must be at least one, since
no classification is available after the first iteration. See
`select_nonlinear_relaxation_model` for details.
"""
function ConvergenceMonitorRelaxation(; w_min = 0.1, dw = 0.2, dw_increase = nothing, dw_decrease = nothing, w_max = 1.0, warmup_iterations = 4)
    if warmup_iterations < 1
        throw(ArgumentError("warmup_iterations must be at least 1, got $warmup_iterations: the relaxation is based on the convergence monitor classification of the previous iteration, which is not available after the first iteration."))
    end
    if isnothing(dw_increase)
        dw_increase = dw / 2
    end
    if isnothing(dw_decrease)
        dw_decrease = dw
    end
    return ConvergenceMonitorRelaxation(w_min, w_max, dw_decrease, dw_increase, warmup_iterations)
end

"""
    set_convergence_monitor_relaxation!(config; max_nonlinear_iterations = 50, convergence_monitor_args = NamedTuple(), relaxation_args...)

Utility for setting `ConvergenceMonitorRelaxation` to the simulator config. This
function also sets a `ConvergenceMonitorCuttingCriterion` to the config, with
`convergence_monitor_args` passed to `set_convergence_monitor_cutting_criterion!`,
while `relaxation_args` are passed to the `ConvergenceMonitorRelaxation`
constructor.
"""
function set_convergence_monitor_relaxation!(
        config;
        max_nonlinear_iterations = 50,
        convergence_monitor_args = NamedTuple(),
        relaxation_args...
    )

    set_convergence_monitor_cutting_criterion!(
        config;
        max_nonlinear_iterations = max_nonlinear_iterations,
        convergence_monitor_args...
    )

    rel = ConvergenceMonitorRelaxation(; relaxation_args...)
    config[:relaxation] = rel
    return config

end

"""
    Jutul.select_nonlinear_relaxation_model(model, rel_type::ConvergenceMonitorRelaxation, reports, ω)

Relaxation strategy based on convergence monitoring, called after each
nonlinear iteration with the step reports `reports` of the current ministep
(one per iteration so far) to select the relaxation factor for the linear solve
of the next iteration. The cutting criterion runs after this function, so the
current report `reports[end]` has no convergence monitor data yet, and the
classification of the previous iteration, `reports[end - 1]`, is used.

If `length(reports) <= warmup_iterations`, the relaxation factor `ω` is
returned unchanged. Otherwise, it is decreased by `dw_decrease` if any
unconverged measure in `reports[end - 1]` is oscillating, increased by
`dw_increase` if no measure is classified as bad, and left unchanged if some
measure is bad but none of the unconverged measures oscillate. The result is
clamped to `[w_min, w_max]`.
"""
function Jutul.select_nonlinear_relaxation_model(model, rel_type::ConvergenceMonitorRelaxation, reports, ω)

    if length(reports) > rel_type.warmup_iterations
        (; dw_decrease, dw_increase, w_max, w_min) = rel_type

        report = reports[end - 1]
        if !haskey(report, :convergence_monitor)
            error(
                "ConvergenceMonitorRelaxation requires convergence monitor data in the step reports. " *
                    "Use set_convergence_monitor_relaxation! to set up the relaxation, or configure a " *
                    "ConvergenceMonitorCuttingCriterion as the cutting criterion (e.g., with " *
                    "set_convergence_monitor_cutting_criterion!)."
            )
        end
        distance = report[:convergence_monitor][:distance]
        status = report[:convergence_monitor][:status]
        oscillating = report[:convergence_monitor][:oscillation]
        oscillating = any(oscillating .&& (distance .> 1.0))
        if any(status .== -1)
            status = :bad
        elseif all(status .== 1)
            status = :good
        else
            status = :ok
        end

        if oscillating
            ω = ω - dw_decrease
        elseif status in (:good, :ok)
            ω = ω + dw_increase
        else
            @assert status == :bad "Unknown status: $status"
        end
        ω = clamp(ω, w_min, w_max)

    end

    return ω

end
