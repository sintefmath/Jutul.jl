module JutulLBFGSBExt
import Jutul
import LBFGSB

function Jutul.check_lbfgsb_availability_impl()
    return true
end

import Jutul.DictOptimization as DO

function DO.optimize_implementation(
        problem::DO.JutulOptimizationProblem, ::Val{:lbfgsb};
        grad_tol = Jutul.DEFAULT_OPTIMIZATION_TOLERANCES.grad_tol,
        obj_change_tol = Jutul.DEFAULT_OPTIMIZATION_TOLERANCES.obj_change_tol,
        obj_change_tol_rel = Jutul.DEFAULT_OPTIMIZATION_TOLERANCES.obj_change_tol_rel,
        max_it = 25,
        maxfun = 4 * max_it,
        maximize = false,
        scale = true,
        strict_scale = false,
        kwarg...
    )
    F = DO.setup_optimization_functions(
        problem,
        maximize = maximize,
        scale = scale,
        strict_scale = strict_scale
    )
    # LBFGSB compares normalized objective change to factr * eps(Float64).
    change_tol = Jutul.optimization_absolute_tolerance(1.0, obj_change_tol, obj_change_tol_rel)
    factr = if change_tol == Inf
        0.0
    else
        change_tol / eps(Float64)
    end
    _, x = LBFGSB.lbfgsb(
        F.f, F.g, F.x0;
        lb = F.min,
        ub = F.max,
        iprint = 1,
        factr = factr,
        pgtol = grad_tol,
        maxiter = max_it,
        maxfun = maxfun,
        kwarg...
    )
    return (F.descale(x), F.history)
end
end
