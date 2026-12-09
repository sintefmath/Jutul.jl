module LevenbergMarquardt

using LinearAlgebra: Diagonal, I, Symmetric, diag, dot, norm
using Printf: @printf
import ..Jutul: DEFAULT_OPTIMIZATION_TOLERANCES, optimization_absolute_tolerance, optimization_converged

export levenberg_marquardt, box_lm, unit_box_lm

"""
    levenberg_marquardt(x0, f; lower = -Inf, upper = Inf, kwargs...)

Minimize the nonlinear least-squares objective `sum(abs2, r)` with optional box
bounds. The callback `f(x)` returns `(r, J)`, a residual vector and its Jacobian
with `size(J) == (length(r), length(x))`. Both dense and sparse Jacobians are
supported. The damping and projected steps follow the approach used in
[MRST's `unitBoxLM`](https://github.com/SINTEF-AppliedCompSci/MRST/blob/main/autodiff/optimization/optim/unitBoxLM.m).

Bounds can be scalars or vectors. Use `-Inf` and `Inf` for absent lower and upper
bounds, or equal finite endpoints for a fixed parameter. `x0` must be feasible.
Nonfinite trial evaluations are rejected and the step is retried with more damping
or a smaller trust region.

# Keywords
- `lambda_init = 0.01`, `lambda_min = 1e-6`, `lambda_max = 1e6`: Initial damping and its limits.
- `lambda_increase = 8.0`, `lambda_decrease = 5.0`: Damping factors for poor and good model agreement.
- `ratio_thresholds = (0.25, 0.75)`: Thresholds for poor and good agreement.
- `scaled_damping = false`: Scale the damping by the diagonal of the Gauss–Newton matrix.
- `update_strategy = :simple`: Update the damping directly. Use `:trust_region` to adjust a step radius.
- `radius_increase = 2.0`, `radius_decrease = 0.25`: Factors for expanding and shrinking the trust region.
- `grad_tol = 1e-6`: Absolute infinity-norm tolerance for the projected gradient of `sum(abs2, r) / 2`.
- `obj_change_tol = 1e-6`: Absolute objective change tolerance between accepted iterates.
- `obj_change_tol_rel = Inf`: Relative objective change tolerance, based on the previous objective magnitude.
- `update_tol = Inf`: Optional Euclidean norm tolerance for an accepted step.
- `obj_tol = Inf`, `obj_rel_tol = Inf`: Optional absolute objective tolerance and tolerance relative to the initial objective.
- `max_it = 20`, `max_fun_evals = 1 + 2max_it`: Limits on accepted steps and callback evaluations, respectively.
- `time_limit = Inf`: Time limit in seconds, checked between callback evaluations.
- `print = 1`: Use `0` to silence iteration output.

Convergence requires meeting all enabled tolerances.

Returns `(v, x, history)` with the best objective and parameters. The history
fields `val`, `u`, `pg`, `lambda`, `rho`, `n_it`, and `du` record the objective,
parameters, projected gradient norm, damping, agreement ratio, evaluations since
the last accepted point, and step norm at each accepted point, including `x0`.
`history.n_fun_evals` counts all evaluations and `history.status` gives the stopping reason.
"""
function levenberg_marquardt(
        x0::AbstractVector{<:Real}, f;
        lower = -Inf,
        upper = Inf,
        lambda_init = 0.01,
        lambda_min = 1.0e-6,
        lambda_max = 1.0e6,
        lambda_increase = 8.0,
        lambda_decrease = 5.0,
        ratio_thresholds = (0.25, 0.75),
        scaled_damping = false,
        update_strategy = :simple,
        radius_increase = 2.0,
        radius_decrease = 0.25,
        grad_tol = DEFAULT_OPTIMIZATION_TOLERANCES.grad_tol,
        update_tol = Inf,
        obj_tol = Inf,
        obj_rel_tol = Inf,
        obj_change_tol_rel = DEFAULT_OPTIMIZATION_TOLERANCES.obj_change_tol_rel,
        obj_change_tol = DEFAULT_OPTIMIZATION_TOLERANCES.obj_change_tol,
        max_it::Integer = 20,
        max_fun_evals::Integer = 1 + 2max_it,
        time_limit = Inf,
        print = 1
    )
    start_time = time_ns()
    max_it >= 0 || throw(ArgumentError("max_it must be nonnegative"))
    max_fun_evals >= 1 || throw(ArgumentError("max_fun_evals must be positive"))
    0 < lambda_min <= lambda_init <= lambda_max < Inf || throw(ArgumentError("Damping must satisfy 0 < lambda_min ≤ lambda_init ≤ lambda_max < Inf"))
    1 < lambda_increase < Inf && 1 < lambda_decrease < Inf || throw(ArgumentError("Damping update factors must be finite and greater than one"))
    1 < radius_increase < Inf && 0 < radius_decrease < 1 || throw(ArgumentError("Radius factors must satisfy 1 < radius_increase < Inf and 0 < radius_decrease < 1"))
    length(ratio_thresholds) == 2 || throw(ArgumentError("Expected two model agreement thresholds"))
    poor, good = ratio_thresholds
    0 < poor < good < 1 || throw(ArgumentError("Model agreement thresholds must satisfy 0 < poor < good < 1"))
    update_strategy in (:simple, :trust_region) || throw(ArgumentError("update_strategy must be :simple or :trust_region"))
    trust_region = update_strategy == :trust_region

    n = length(x0)
    n > 0 || throw(ArgumentError("Expected at least one initial parameter"))
    lb = lm_bound(lower, n, "lower")
    ub = lm_bound(upper, n, "upper")
    T = float(eltype(x0))
    any(isfinite, lb) && (T = promote_type(T, eltype(lb)))
    any(isfinite, ub) && (T = promote_type(T, eltype(ub)))
    x = Vector{T}(x0)
    all(isfinite, x) && all(lb .<= x .<= ub) || throw(ArgumentError("Initial parameters must be finite and within the bounds"))

    residual, jacobian = f(x)
    do_transpose = size(jacobian, 2) == length(residual) && size(jacobian, 1) != length(residual)
    if do_transpose
        jacobian = transpose(jacobian)
    end
    val = lm_objective(residual, jacobian, n)
    isfinite(val) || throw(ArgumentError("Initial residual and Jacobian must be finite"))
    n_residuals = length(residual)
    previous_val = val
    obj_target = optimization_absolute_tolerance(val, obj_tol, obj_rel_tol)
    n_fun_evals = 1
    n_trials = 0
    λ, λ_min, λ_max = promote(float(lambda_init), float(lambda_min), float(lambda_max))
    radius = nothing
    model = lm_model(residual, jacobian, x, lb, ub, scaled_damping)
    history = (
        val = [val], u = [copy(x)], pg = [model.pg], lambda = [λ],
        rho = [oftype(float(val), NaN)], n_it = [1], du = [zero(norm(x))],
    )
    if print > 0
        println(" It. | Objective  | Proj. grad | Damping    | Evals")
        println("---------------------------------------------------")
        print_lm_iteration(history)
    end

    local status
    while true
        converged = optimization_converged(model.pg, val, previous_val, grad_tol, obj_change_tol, obj_change_tol_rel)
        status = if converged && val <= obj_target && history.du[end] <= update_tol
            :converged
        elseif length(history.val) > max_it
            :max_it
        elseif n_fun_evals >= max_fun_evals
            :max_fun_evals
        elseif (time_ns() - start_time) / 1.0e9 >= time_limit
            :time_limit
        else
            nothing
        end
        isnothing(status) || break

        step, λ = lm_step(model, λ, λ_min, λ_max, radius)
        trial = copy(x)
        trial[model.free] .= x[model.free] .+ step
        trial .= clamp.(trial, lb, ub)
        actual_step = trial - x
        predicted = lm_reduction(model, actual_step)
        if !(isfinite(predicted) && predicted > 0)
            # Clipping a coupled Gauss–Newton step can spoil descent. Use the
            # Cauchy step along the projected gradient in that case.
            direction = -clamp.(model.g, x .- ub, x .- lb)
            d_free = direction[model.free]
            curvature = dot(direction, model.H, direction) + λ * dot(d_free, model.damping, d_free)
            α = min(1, -dot(model.g, direction) / curvature)
            if !isnothing(radius)
                α = min(α, radius / norm(direction))
            end
            trial .= clamp.(x .+ α .* direction, lb, ub)
            actual_step = trial - x
            predicted = lm_reduction(model, actual_step)
        end
        if !(isfinite(predicted) && predicted > 0)
            status = :no_descent
            break
        end

        step_norm = norm(actual_step)
        if trust_region && isnothing(radius)
            radius = step_norm
        end
        trial_r, trial_J = f(trial)
        if do_transpose
            trial_J = transpose(trial_J)
        end
        n_fun_evals += 1
        n_trials += 1
        trial_val = lm_objective(trial_r, trial_J, n, n_residuals)
        ρ = isfinite(trial_val) ? (val - trial_val) / predicted : -Inf
        if ρ > 0
            previous_val, x, val = val, trial, trial_val
            model = lm_model(trial_r, trial_J, x, lb, ub, scaled_damping)
            push!(history.val, val)
            push!(history.u, copy(x))
            push!(history.pg, model.pg)
            push!(history.lambda, λ)
            push!(history.rho, ρ)
            push!(history.n_it, n_trials)
            push!(history.du, step_norm)
            n_trials = 0
            print > 0 && print_lm_iteration(history)
        end

        if ρ < poor
            if trust_region
                radius = radius_decrease * min(radius, step_norm)
            elseif λ < λ_max
                λ = min(λ * lambda_increase, λ_max)
            elseif ρ <= 0
                status = :lambda_max
                break
            end
        elseif ρ > good
            if trust_region
                radius = max(radius, radius_increase * step_norm)
            else
                λ = max(λ / lambda_decrease, λ_min)
            end
        end
    end
    return (val, x, (; history..., n_fun_evals, status))
end

"""
    box_lm(x0, f, lb, ub; kwargs...)

Solve a nonlinear least-squares problem with `lb ≤ x ≤ ub`. See
[`levenberg_marquardt`](@ref) for the callback, options, and return values.
"""
function box_lm(x0, f, lb, ub; kwargs...)
    return levenberg_marquardt(x0, f; lower = lb, upper = ub, kwargs...)
end

"""
    unit_box_lm(x0, f; kwargs...)

Solve a nonlinear least-squares problem with `0 ≤ x ≤ 1`. See
[`levenberg_marquardt`](@ref) for the callback, options, and return values.
"""
function unit_box_lm(x0, f; kwargs...)
    return box_lm(x0, f, 0, 1; kwargs...)
end

lm_bound(bound::Real, n, _) = fill(bound, n)
function lm_bound(bound::AbstractVector{<:Real}, n, side)
    length(bound) == n || throw(DimensionMismatch("The $side bound must have $n entries"))
    return collect(bound)
end

function lm_objective(r, J, n, m = nothing)
    r isa AbstractVector{<:Real} && J isa AbstractMatrix{<:Real} ||
        throw(ArgumentError("The callback must return a real residual vector and Jacobian matrix"))
    m = isnothing(m) ? length(r) : m
    length(r) == m && size(J) == (m, n) || throw(DimensionMismatch("Expected $m residuals and a $m × $n Jacobian"))
    return all(isfinite, J) ? sum(abs2, r) : Inf
end

function lm_model(r, J, x, lb, ub, scaled_damping)
    g = J' * r
    H = J' * J
    pg = norm(clamp.(g, x .- ub, x .- lb), Inf)
    free = (lb .< ub) .& .!(((x .== lb) .& (g .> 0)) .| ((x .== ub) .& (g .< 0)))
    Hr = all(free) ? H : H[free, free]
    gr = g[free]
    damping = I
    if scaled_damping && !isempty(gr)
        d = diag(Hr)
        largest = maximum(d)
        floor = iszero(largest) ? one(largest) : max(largest / 1000, eps(float(largest)))
        damping = Diagonal(max.(d, floor))
    end
    return (; g, H, pg, free, Hr, gr, damping)
end

lm_reduction(model, step) = -dot(step, 2 .* model.g .+ model.H * step)

function lm_step(model, λ, λ_min, λ_max, radius)
    solve(λ) = -(Symmetric(model.Hr + λ * model.damping) \ model.gr)
    step = solve(λ)
    isnothing(radius) && return (step, λ)
    step_norm = norm(step)
    0.9radius <= step_norm <= radius && return (step, λ)

    # Keep the feasible step at the upper end of the damping bracket.
    if step_norm > radius
        low, high = λ, λ_max
        step = solve(high)
        step_norm = norm(step)
        if step_norm > radius
            return (step .* (radius / step_norm), high)
        end
    else
        low, high = λ_min, λ
        low_step = solve(low)
        norm(low_step) <= radius && return (low_step, low)
    end
    for _ in 1:24
        mid = exp((log(low) + log(high)) / 2)
        low < mid < high || break
        candidate = solve(mid)
        candidate_norm = norm(candidate)
        if candidate_norm > radius
            low = mid
        else
            step, high = candidate, mid
            candidate_norm >= 0.9radius && break
        end
    end
    return (step, high)
end

function print_lm_iteration(history)
    return @printf(
        "%4d | %.4e | %.4e | %.4e | %5d\n", length(history.val) - 1,
        history.val[end], history.pg[end], history.lambda[end], history.n_it[end]
    )
end

end
