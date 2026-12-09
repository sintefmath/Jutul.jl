const DEFAULT_OPTIMIZATION_TOLERANCES = (
    grad_tol = 1.0e-6,
    obj_change_tol = 1.0e-6,
    obj_change_tol_rel = Inf,
)

function optimization_converged(pg, value, previous_value, grad_tol, obj_change_tol, obj_change_tol_rel)
    if !(pg <= grad_tol)
        return false
    end
    change_tol = optimization_absolute_tolerance(previous_value, obj_change_tol, obj_change_tol_rel)
    return abs(value - previous_value) <= change_tol
end

function optimization_absolute_tolerance(reference_value, abs_tol, rel_tol)
    # Older callers also use -Inf to disable a tolerance.
    if abs_tol == -Inf
        abs_tol = Inf
    end
    if isinf(rel_tol)
        return abs_tol
    end
    return min(abs_tol, rel_tol * abs(reference_value))
end
