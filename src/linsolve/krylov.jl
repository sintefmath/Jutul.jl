import LinearAlgebra.mul!

export GenericKrylov

mutable struct PrecondWrapper{T}
    const op::T
    count::Int
    time::Float64
    function PrecondWrapper(op::T; count = 0, time = 0.0) where {T <: LinearOperator}
        return new{T}(op, count, time)
    end
end

Base.eltype(p::PrecondWrapper) = eltype(p.op)

function LinearAlgebra.mul!(x, p::PrecondWrapper, y)
    return out = mul!(x, p, y, true, false)
end

function LinearAlgebra.mul!(x, p::PrecondWrapper, y, α, β)
    t = @elapsed x = mul!(x, p.op, y, α, β)
    p.count += 1
    p.time += t
    return x
end

abstract type AbstractKrylov end

"""
    GenericKrylov(solver = :gmres; preconditioner = nothing; <kwarg>)

Solver that wraps `Krylov.jl` with support for preconditioning.
"""
mutable struct GenericKrylov <: AbstractKrylov
    solver::Symbol
    scaling::Symbol
    preconditioner
    storage
    storage_scaling
    x
    r_norm
    config::IterativeSolverConfig
    function GenericKrylov(solver = :gmres; scaling = :none, preconditioner = nothing, kwarg...)
        @assert scaling == :diagonal || scaling == :none || scaling == :dt
        return new(solver, scaling, preconditioner, nothing, nothing, nothing, nothing, IterativeSolverConfig(; kwarg...))
    end
end

function linear_solver_tolerance(k::AbstractKrylov, arg...; kwarg...)
    return linear_solver_tolerance(k.config, arg...; kwarg...)
end

function Base.show(io::IO, krylov::GenericKrylov)
    rtol = linear_solver_tolerance(krylov, :relative)
    atol = linear_solver_tolerance(krylov, :absolute)
    return print(io, "Generic Krylov using $(krylov.solver) (ϵₐ=$atol, ϵ=$rtol) with prec = $(typeof(krylov.preconditioner))")
end

function preconditioner(krylov::AbstractKrylov, sys, context, model, storage, recorder)
    M = krylov.preconditioner
    Ft = eltype(vector_residual(sys))
    if isnothing(M)
        op = I
    else
        linop = linear_operator(M, Ft, sys, context, model, storage, recorder)
        op = PrecondWrapper(linop)
    end
    return op
end

function linear_solve!(
        sys::LSystem,
        krylov::GenericKrylov,
        context::JutulContext,
        model::JutulModel,
        storage = nothing,
        dt = nothing,
        recorder = ProgressRecorder(),
        executor = default_executor();
        dx = sys.dx_buffer,
        r = missing,
        atol = linear_solver_tolerance(krylov, :absolute),
        rtol = linear_solver_tolerance(krylov, :relative),
        rtol_nl = linear_solver_tolerance(krylov, :nonlinear_relative),
        rtol_relaxed = linear_solver_tolerance(krylov, :relaxed_relative)
    )
    return krylov_linear_solve!(
        sys, krylov, context, model, storage, dt, recorder, executor, dx, r;
        atol = atol,
        rtol = rtol,
        rtol_nl = rtol_nl,
        rtol_relaxed = rtol_relaxed
    )
end

function linear_solve!(
        sys::LSystem,
        krylov::GenericKrylov,
        model::JutulModel,
        arg...;
        kwarg...
    )
    return linear_solve!(sys, krylov, model.context, model, arg...; kwarg...)
end

function krylov_linear_solve!(
        sys::LSystem,
        krylov::GenericKrylov,
        context::JutulContext,
        model::JutulModel,
        storage,
        dt,
        recorder,
        executor,
        dx,
        r;
        atol = linear_solver_tolerance(krylov, :absolute),
        rtol = linear_solver_tolerance(krylov, :relative),
        rtol_nl = linear_solver_tolerance(krylov, :nonlinear_relative),
        rtol_relaxed = linear_solver_tolerance(krylov, :relaxed_relative),
        update_preconditioner = true,
        prepare_solve = true
    )
    cfg = krylov.config
    prec = krylov.preconditioner
    t_prep = @elapsed @tic "prepare" if prepare_solve
        sys = krylov_scale_system!(sys, krylov, dt)
        prepare_linear_solve!(sys)
    end
    op = linear_operator(sys)
    t_prec = @elapsed @tic "precond" if update_preconditioner
        update_preconditioner!(prec, sys, context, model, storage, recorder, executor)
    end
    if ismissing(r)
        r = vector_residual(sys)
    end
    Ft = eltype(r)
    prec_op = preconditioner(krylov, sys, context, model, storage, recorder)
    v = Int64(cfg.verbose)
    max_it = cfg.max_iterations
    min_it = cfg.min_iterations
    use_relaxed_tol = !isnothing(recorder) && !isnothing(rtol_nl)
    use_true_rel_norm = cfg.true_residual

    if use_relaxed_tol || use_true_rel_norm
        r_k = norm(r, 2)
        if use_true_rel_norm
            # Try to avoid relative reduction in preconditioned norm
            atol = atol + rtol * r_k
            rtol = 0.0
        end
        if use_relaxed_tol
            it = subiteration(recorder)
            r_k = norm(r)
            r_0 = krylov.r_norm
            if it == 1
                krylov.r_norm = r_k
            elseif !isnothing(rtol_nl) && !isnothing(r_0)
                maybe_rtol = r_0 * rtol_nl / r_k
                rtol = max(min(maybe_rtol, rtol_relaxed), rtol)
            end
        end
    end

    if min_it > 1
        rel_tol = rtol
        abs_tol = atol
        callback = solver -> krylov_termination_criterion(solver, abs_tol, rel_tol, min_it)
        # Set to small numbers so the callback fully controls convergence checks
        atol = 1.0e-20
        rtol = 1.0e-20
        manual_conv = true
    else
        callback = solver -> false
        manual_conv = false
    end
    if cfg.precond_side == :right
        preconditioner_arg = (N = prec_op,)
    else
        preconditioner_arg = (M = prec_op,)
    end
    solve_f, F = krylov_jl_solve_function(krylov, op, r)
    # Krylov workspaces use the context's floating-point type and require
    # tolerances of that type as well (notably for Float32 KA contexts).
    solver_rtol = convert(Ft, rtol)
    solver_atol = convert(Ft, atol)
    @tic "solve" solve_f(
        F, op, r;
        preconditioner_arg...,
        itmax = max_it,
        verbose = v,
        rtol = solver_rtol,
        atol = solver_atol,
        history = true,
        callback = callback,
        cfg.arguments...
    )
    x, stats = (krylov.storage.x, krylov.storage.stats)
    res = stats.residuals
    n = length(res) - 1
    solved = stats.solved
    msg = stats.status
    if n > 1
        initial_res = res[1]
        final_res = res[end]
    else
        initial_res = norm(r, 2)
        final_res = norm(op * x - r, 2)
    end

    bad_auto = !manual_conv && !solved
    bad_manual = manual_conv && stats.niter == max_it
    if (bad_manual || bad_auto)
        bad_msg = "Linear solver: $msg, final residual: $final_res, rel. value $(final_res / initial_res). rtol = $rtol, atol = $atol, max_it = $max_it"
        if final_res / initial_res > 1.0
            error("Bad linear solve: $bad_msg")
        elseif v > 0
            @warn bad_msg
        end
    elseif v > 0
        @debug "$n lsolve its: Final residual $final_res, rel. value $(final_res / initial_res)."
    end
    @tic "update dx" update_dx_from_vector!(sys, x, dx = dx)
    if prec_op isa PrecondWrapper
        t_prec_op = prec_op.time
        t_prec_count = prec_op.count
    else
        t_prec_op = 0.0
        t_prec_count = 0
    end
    return linear_solve_return(solved, n, stats, precond = t_prec_op, precond_count = t_prec_count, prepare = t_prec + t_prep)
end

function krylov_linear_solve!(
        sys::LSystem,
        krylov::GenericKrylov,
        context::JutulContext,
        model::JutulModel,
        storage,
        dt,
        recorder,
        executor,
        dx::AbstractMatrix,
        r_matrix::AbstractMatrix;
        atol = linear_solver_tolerance(krylov, :absolute),
        rtol = linear_solver_tolerance(krylov, :relative),
        rtol_nl = linear_solver_tolerance(krylov, :nonlinear_relative),
        rtol_relaxed = linear_solver_tolerance(krylov, :relaxed_relative)
    )
    # Vector valued objective / multiple rhs version
    size(dx, 2) == size(r_matrix, 2) || throw(ArgumentError("dx and r must have the same number of columns."))
    r_buffer = sys.r_buffer
    dx_buffer = sys.dx_buffer
    nrhs = size(r_matrix, 2)
    for idx in 1:nrhs
        vec(r_buffer) .= view(r_matrix, :, idx)
        # Reduce each RHS, but factorize the Schur blocks and update the
        # preconditioner only once for this linear solve.
        is_first = idx == 1
        prepare_linear_solve!(sys, update = is_first)
        r_sys = vector_residual(sys)
        if is_first
            prec = krylov.preconditioner
            update_preconditioner!(prec, sys, context, model, storage, recorder, executor)
        end
        krylov_linear_solve!(
            sys, krylov, context, model, storage, dt, recorder, executor, sys.dx_buffer, r_sys;
            atol = atol,
            rtol = rtol,
            rtol_nl = rtol_nl,
            rtol_relaxed = rtol_relaxed,
            update_preconditioner = false,
            prepare_solve = false
        )
        dx[:, idx] .= vec(dx_buffer)
    end
    # TODO stats.
    return
end

function krylov_scale_system!(sys, krylov::GenericKrylov, dt)
    sys, krylov.storage_scaling = apply_scaling_to_linearized_system!(sys, krylov.storage_scaling, krylov.scaling, dt)
    return sys
end

function krylov_termination_criterion(solver, atol, rtol, min_its)
    res = solver.stats.residuals
    tol = atol + rtol * res[1]
    ok_tol = res[end] <= tol
    ok_its = length(res) > min_its
    done = ok_tol && ok_its
    return done
end

function is_mutating(f)
    return String(Symbol(f))[end] == '!'
end

function krylov_jl_solve_function(krylov::AbstractKrylov, op, r, solver = krylov.solver)
    if isnothing(krylov.storage)
        krylov.storage = Krylov.krylov_workspace(Val(solver), op, r)
    end
    return (Krylov.krylov_solve!, krylov.storage)
end
