module JutulLBFGSBExt
    using Jutul
    import LBFGSB

    function Jutul.check_lbfgsb_availability_impl()
        return true
    end

    import Jutul.DictOptimization as DO

    function DO.optimize_implementation(
            problem::DO.JutulOptimizationProblem, ::Val{:lbfgsb};
            grad_tol = 1.0e-6,
            obj_change_tol = 1.0e-6,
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
        _, x = LBFGSB.lbfgsb(
            F.f, F.g, F.x0;
            lb = F.min,
            ub = F.max,
            iprint = 1,
            factr = 1.0 / obj_change_tol,
            pgtol = grad_tol,
            maxiter = max_it,
            maxfun = maxfun,
            kwarg...
        )
        return (F.descale(x), F.history)
    end
end
