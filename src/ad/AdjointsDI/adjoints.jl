import Jutul: AdjointPackedResult, JUTUL_IS_CI
import ProgressMeter: @showprogress

function solve_adjoint_generic(
        X, F, states, reports_or_timesteps, G;
        # n_objective = nothing,
        extra_timing = false,
        extra_output = false,
        state0 = missing,
        forces = missing,
        packed_forces = missing,
        info_level = 0,
        strict = false,
        kwarg...
    )
    packed_steps = AdjointPackedResult(states, reports_or_timesteps, forces; strict = strict)
    Jutul.set_global_timer!(extra_timing)
    N = length(states)
    # Allocation part
    if info_level > 1
        jutul_message("Adjoints", "Setting up storage...", color = :blue)
    end
    t_storage = @elapsed storage = setup_adjoint_storage_generic(
        X, F, packed_steps, G;
        info_level = info_level,
        state0 = state0,
        packed_forces,
        kwarg...
    )

    if info_level > 1
        jutul_message("Adjoints", "Storage set up in $(Jutul.get_tstr(t_storage)).", color = :blue)
    end
    n_param_static = storage[:n_static]
    n_param_static == length(X) || error("Internal error: static parameter length mismatch.")
    ∇G = zeros(n_param_static)

    # Solve!
    if info_level > 1
        jutul_message("Adjoints", "Solving $N adjoint steps...", color = :blue)
    end
    solve_adjoint_generic!(
        ∇G, X, F, storage, packed_steps, G;
        info_level = info_level,
        state0 = state0,
        packed_forces,
    )
    Jutul.print_global_timer(extra_timing; text = "Adjoint solve detailed timing")
    if extra_output
        return (∇G, storage)
    else
        return ∇G
    end
end

function solve_adjoint_generic!(∇G, X, F, storage, states, dt, G; strict = false, kwarg...)
    packed_steps = AdjointPackedResult(states, dt, missing; strict = strict)
    return solve_adjoint_generic!(∇G, X, F, storage, packed_steps, G; kwarg...)
end

function solve_adjoint_generic!(
        ∇G, X, F, storage, packed_steps::AdjointPackedResult, G;
        info_level = 0,
        state0 = missing,
        extra_timing = false,
        packed_forces = missing
    )
    Jutul.set_global_timer!(extra_timing)
    t_solve = @elapsed begin
        N = length(packed_steps)
        case = setup_case(X, F, packed_steps, state0, :all)
        storage[:case_without_ad][] = case
        if F != storage[:F_input]
            @warn "The function F used in the solve should be the same as the one used in the setup."
        end
        F_static = storage[:F_static]
        is_fully_dynamic = storage[:F_fully_dynamic]
        if is_fully_dynamic
            Y = X
            dYdX = missing
        else
            prep = storage[:dF_static_dX_prep]
            backend = storage[:backend_di]
            @tic "setup_jacobian_di" Y, dYdX = value_and_jacobian(F_static, prep, backend, X)
        end
        G = Jutul.adjoint_wrap_objective(G, case.model)
        @tic "reset" Jutul.adjoint_reset_parameters!(storage, case.parameters)

        @tic "packed_steps" packed_steps = set_packed_result_dynamic_values!(packed_steps, case; packed_forces)
        H = storage[:adjoint_objective_helper]
        H.num_evals = 0
        H.packed_steps = packed_steps
        dG_dynamic = storage[:dynamic_buffer]
        idx_for_sparsity = get_objective_sparsity_evaluation_steps(packed_steps, storage[:sparsity_step_type])
        if storage[:deps_ad] == :jutul
            @assert !is_fully_dynamic "Fully dynamic dependencies must use :di adjoints."
            dG_dynamic_prm = storage[:dynamic_buffer_parameters]
            @tic "jutul_adjoint" Jutul.solve_adjoint_sensitivities!(
                dG_dynamic_prm, storage, packed_steps, G;
                info_level = info_level,
                objective_sparsity_steps = idx_for_sparsity
            )
            dstate0 = storage[:dstate0]
            if !ismissing(dstate0)
                dG_dynamic_state0 = storage[:dynamic_buffer_state0]
                dG_dynamic_state0 .= dstate0
            end
        else
            # Do sparsity detection if not already done.
            if info_level > 1
                jutul_message("Adjoints", "Updating sparsity patterns.", color = :blue)
            end

            @tic "objective_sparsity" Jutul.update_objective_sparsity!(storage, G, packed_steps, :forward, idx_for_sparsity)
            # Set gradient to zero before solve starts
            @. dG_dynamic = 0.0
            @tic "sensitivities" begin
                if info_level > 0
                    jutul_message("Jutul", "Solving $N adjoint steps")
                end
                if info_level == 0 && !JUTUL_IS_CI
                    p = Progress(N, color = :blue, desc = "Progress")
                else
                    p = missing
                end
                for i in N:-1:1
                    if info_level > 0
                        jutul_message("Step $i/$N", "Solving adjoint system.", color = :blue)
                    elseif !ismissing(p)
                        next!(p)
                    end
                    update_sensitivities_generic!(dG_dynamic, Y, H, i, G, storage, packed_steps)
                end
            end
            dparam = storage.dparam
            if !isnothing(dparam)
                @. dG_dynamic += dparam
            end
        end

        if is_fully_dynamic
            copyto!(∇G, dG_dynamic)
        else
            mul!(∇G, dYdX', dG_dynamic)
        end
    end
    if info_level > 1
        num_evals = storage[:adjoint_objective_helper].num_evals
        jutul_message("Adjoints", "Adjoints solved in $(Jutul.get_tstr(t_solve)) ($num_evals residual evaluations).", color = :blue)
    end
    Jutul.print_global_timer(extra_timing; text = "Adjoint solve detailed timing")
    all(isfinite, ∇G) || error("Adjoint solve resulted in non-finite gradient values.")
    return ∇G
end

function setup_adjoint_storage_generic(x, F, states, dt, objective; kwarg...)
    packed_steps = AdjointPackedResult(states, dt, missing)
    return setup_adjoint_storage_generic(x, F, packed_steps, objective; kwarg...)
end

function setup_adjoint_storage_generic(
        X, F, packed_steps::AdjointPackedResult, G;
        state0 = missing,
        do_prep = true,
        di_sparse = true,
        deps = :case,
        deps_ad = :jutul,
        n_objective = missing,
        deps_targets = nothing,
        backend = Jutul.default_di_backend(sparse = di_sparse),
        info_level = 0,
        single_step_sparsity = true,
        sparsity_step_type::Symbol = :all,
        use_sparsity = true,
        simulator = missing,
        linear_solver = missing,
        packed_forces = missing
    )
    case = setup_case(X, F, packed_steps, state0, :all)
    G = Jutul.adjoint_wrap_objective(G, case.model)
    if ismissing(n_objective)
        obj = Jutul.evaluate_objective(G, case.model, packed_steps, input_data = case.input_data)
        if obj isa AbstractVector
            n_objective = length(obj)
        else
            n_objective = nothing
        end
    end
    has_multiple_rhs = !isnothing(n_objective)
    packed_steps = set_packed_result_dynamic_values!(packed_steps, case; packed_forces)
    if ismissing(backend)
        backend = Jutul.default_di_backend(sparse = di_sparse)
    end
    model = case.model
    execution_model = model
    mixed_cross_terms_on_host = true
    if !ismissing(simulator)
        execution_model = Jutul.get_simulator_model(simulator)
        if execution_model isa Jutul.MultiModel &&
                execution_model.context isa Jutul.KernelAbstractionsContext
            execution_storage = Jutul.get_simulator_storage(simulator)
            if haskey(execution_storage, :host_evaluation)
                cross_terms = execution_storage.host_evaluation.cross_term_evaluation
                mixed_cross_terms_on_host = cross_terms.mixed_on_host
            end
        end
    end
    if isnothing(deps_targets)
        deps_targets = Jutul.parameter_targets(model)
    end
    # Two approaches:
    # 1. F_static(X) -> Y (vector of parameters) -> F_dynamic(Y) (updated case)
    # 2. F(X) -> case directly and F_dynamic = F and F_static = identity
    # Three different variants:
    # Approach 1 can differentiate using DI or Jutul adjoints for the F_dynamic part
    # Approach 2 can only differentiate using DI adjoints - uses the entire case setup at all steps
    deps in (:case, :parameters, :parameters_and_state0) || error("deps must be :case, :parameters or :parameters_and_state0. Got $deps.")
    prep_static = nothing
    adj_kwarg = (
        use_sparsity = use_sparsity,
        linear_solver = coalesce(
            linear_solver, Jutul.select_linear_solver(
                execution_model, mode = :adjoint, rtol = 1.0e-6
            )
        ),
        n_objective = n_objective,
        info_level = info_level,
        execution_model = execution_model,
        mixed_cross_terms_on_host = mixed_cross_terms_on_host,
    )
    use_di = deps_ad == :di
    fully_dynamic = deps == :case
    inc_state0 = deps == :parameters_and_state0
    if fully_dynamic || use_di
        storage = Jutul.setup_adjoint_storage_base(
            case.model, case.state0, case.parameters;
            adj_kwarg...
        )
    else
        storage = Jutul.setup_adjoint_storage(
            model;
            state0 = case.state0,
            parameters = case.parameters,
            include_state0 = inc_state0,
            targets = deps_targets,
            adj_kwarg...
        )
    end
    # Prepare Jacobian evaluation
    storage[:case_without_ad] = Ref{JutulCase}(case)
    if fully_dynamic
        # If we are in "fully dynamic" mode we always differentiate the entire
        # setup function. This can be costly but covers everything.
        F_dynamic = F
        F_static = x -> x
        deps_ad = :di
        parameter_map = state0_map = missing
        N_prm = length(X)
        N_state0 = 0
    else
        # We are doing a dynamic-static split for the chain rule. Two options:
        # DifferentiationInterface.jl (DI) for both, or DI for static (X to
        # parameters) and Jutul adjoints for dynamic (parameters to case).
        if use_di
            parameter_map, = Jutul.variable_mapper(
                model, :parameters,
                targets = deps_targets,
                config = nothing
            )
            if inc_state0
                state0_map, = Jutul.variable_mapper(model, :primary)
            else
                state0_map = missing
            end
            prm_model = case.model
        else
            # NOTE: It is important that we use the parameter model here and the
            # corresponding map, as the gradients may otherwise be
            # inconsistently ordered with what we are using inside the adjoint
            # code. We do not really care about the nature of the ordering, just
            # that it is consistent in the code.
            parameter_map = storage.parameter_map
            state0_map = storage.state0_map
            prm_model = storage.parameter_model
        end
        N_prm = Jutul.vectorized_length(case.model, parameter_map)
        if inc_state0
            N_state0 = Jutul.number_of_degrees_of_freedom(case.model)
        else
            N_state0 = 0
        end
        case_no_ad = storage[:case_without_ad]
        cache_static = Dict{Type, AbstractVector}()
        F_static = (X, step_info = missing) -> map_X_to_Y(F, X, prm_model, parameter_map, state0_map, cache_static)
        F_dynamic = (Y, step_info = missing) -> setup_from_vectorized(Y, case, parameter_map, state0_map, case_no_ad; model = prm_model, step_info = step_info)
        if do_prep
            prep_static = prepare_jacobian(F_static, backend, X)
        end
    end
    # Whatever was input - for checking
    storage[:F_input] = F
    # Dynamic part - every timestep
    storage[:F_dynamic] = F_dynamic
    # Static part - once
    storage[:F_static] = F_static
    # Jacobian action
    storage[:dF_static_dX_prep] = prep_static
    storage[:F_fully_dynamic] = fully_dynamic
    # Hints about what type of dependencies are used
    storage[:deps] = deps
    storage[:deps_ad] = deps_ad
    storage[:sparsity_step_type] = sparsity_step_type

    # Switch to Y and F_dynamic(Y) as main function
    Y = F_static(X)
    storage[:n_static] = length(X)
    storage[:n_dynamic] = length(Y)
    # Buffer used for dynamic gradient storage
    prm_idx = 1:N_prm
    state0_idx = (N_prm + 1):(N_prm + N_state0)
    if has_multiple_rhs
        dG_dyn = zeros(eltype(Y), storage[:n_dynamic], n_objective)
        dbuf_prm = view(dG_dyn, prm_idx, :)
        dbuf_state0 = view(dG_dyn, state0_idx, :)
    else
        dG_dyn = similar(Y)
        dbuf_prm = view(dG_dyn, prm_idx)
        dbuf_state0 = view(dG_dyn, state0_idx)
    end
    storage[:dynamic_buffer_parameters] = dbuf_prm
    storage[:dynamic_buffer_state0] = dbuf_state0
    storage[:dynamic_buffer] = dG_dyn

    H = AdjointObjectiveHelper(F_dynamic, G, packed_steps)
    storage[:adjoint_objective_helper] = H
    if do_prep && deps_ad == :di
        if single_step_sparsity == true
            step_index = :firstlast
        else
            step_index = sparsity_step_type::Symbol
        end
        set_objective_helper_step_index!(H, case.model, step_index)
        prep = prepare_jacobian(H, backend, Y)
    else
        prep = nothing
    end
    storage[:prep_di] = prep
    storage[:backend_di] = backend
    if deps_ad == :di
        λ = storage.lagrange
        storage[:lagrange_host] = zeros(eltype(λ), length(λ) + 1)
    end
    function newvector(n)
        if has_multiple_rhs
            return zeros(n, n_objective)
        else
            return zeros(n)
        end
    end
    if use_di
        storage[:dparam] = newvector(storage[:n_dynamic])
    else
        # state0 is a bit strange
        storage[:dparam] = newvector(N_prm)
    end

    return storage
end

# When supplied, packed_forces already contains one entry per stored step.
function set_packed_result_dynamic_values!(packed_steps, case; packed_forces = missing)
    if ismissing(packed_forces)
        f = case.forces
        if f isa Vector
            steps = map(x -> x[:step], packed_steps.step_infos)
            packed_forces = f[steps]
        else
            packed_forces = [f for _ in 1:length(packed_steps)]
        end
    end
    length(packed_forces) == length(packed_steps) || error("Expected $(length(packed_steps)) forces, got $(length(packed_forces)).")
    packed_steps.forces = packed_forces
    packed_steps.state0 = case.state0
    packed_steps.input_data = case.input_data
    return packed_steps
end

function update_sensitivities_generic!(∇G, X, H, i, G, adjoint_storage, packed_steps::AdjointPackedResult)
    state0, state, state_next = Jutul.adjoint_step_state_triplet(packed_steps, i)
    step_info = packed_steps.step_infos[i]
    current_time = step_info[:time]
    report_step = step_info[:step]
    for skey in [:backward, :forward]
        s = adjoint_storage[skey]
        Jutul.recorder_reset!(Jutul.progress_recorder(s), step = report_step, time = current_time)
    end

    λ = Jutul.next_lagrange_multiplier!(adjoint_storage, i, G, state0, state, state_next, packed_steps)
    @assert all(isfinite, λ) "Non-finite lagrange multiplier found in step $i. Linear solver failure?"

    H.step_index = i
    set_objective_helper_step_index!(H, adjoint_storage.forward.model, i)
    prep = adjoint_storage[:prep_di]
    backend = adjoint_storage[:backend_di]
    if isnothing(prep)
        jac = jacobian(H, backend, X)
    else
        jac = jacobian(H, prep, backend, X)
    end
    # jac = jacobian(H, AutoForwardDiff(), X)
    # The last entry stays zero to exclude the objective row from this product.
    λ_host = adjoint_storage.lagrange_host
    copyto!(λ_host, 1, λ, 1, length(λ))
    mul!(∇G, jac', λ_host, 1.0, 1.0)
    # Gradient of partial objective to parameters
    dparam = adjoint_storage.dparam
    if i == length(packed_steps)
        @. dparam = 0
    end
    dobj = jac[end, :]
    @. dparam += dobj
    return ∇G
end

function setup_case(x::AbstractVector, F, packed_steps::AdjointPackedResult, state0, i::Union{Symbol, Int})
    if i isa Symbol
        i == :all || error("Step index `i` must be positive or `:all`. Got $i.")
        all = true
        i = 1
    else
        all = false
        i > 0 || error("Step index `i` must be positive or `:all`. Got $i.")
        i <= length(packed_steps) || error("Step index `i` must be less than or equal to the number of steps. Got $i, but there are only $(length(packed_steps)) steps.")
    end
    # F(X, step_info) -> model*
    # F(X, step_info) -> model, parameters*
    # F(X, step_info) -> model, parameters, forces*
    # F(X, step_info) -> model, parameters, forces*, state0*
    # F(X, step_info) -> case (current step)
    # F(X, step_info) -> case (all steps)
    # *state0 needs to be provided
    packed_step = packed_steps[i]
    step_info = packed_step.step_info
    N = step_info[:Nstep]
    c = unpack_setup(step_info, N, F(x, step_info), all = all)
    if c isa JutulCase
        case = c
    else
        model, p, f, s0 = c
        if ismissing(state0)
            state0 = s0
        end
        if ismissing(f)
            f = packed_step.forces
        end
        if ismissing(p)
            p = Jutul.setup_parameters(model)
        end
        dt = [step_info[:dt]]
        case = JutulCase(model, dt, f, parameters = p, state0 = state0)
    end
    return case
end

function unpack_setup(step_info, N, case::JutulCase; all = false)
    # Either case for all steps or case for current step
    Ns = length(case.dt)
    if Ns > 1
        if case.forces isa Vector
            ismissing(N) || Ns == N || error("case.forces was a vector and expected $N steps, got $Ns.")
        end
        if !all
            case = Base.getindex(case, step_info[:step], check = false)
        end
    end
    return case
end

function unpack_setup(step_info, N, out::Tuple; all = false)
    return unpack_setup(step_info, N, out...; all = all)
end

function unpack_setup(step_info, N, model::Jutul.JutulModel; all = false)
    return (model, missing, missing, missing)
end

function unpack_setup(step_info, N, model::Jutul.JutulModel, parameters; all = false)
    return (model, parameters, missing, missing)
end

function unpack_setup(step_info, N, model::Jutul.JutulModel, parameters, forces; all = false)
    return (model, parameters, forces, missing)
end

function unpack_setup(step_info, N, model::Jutul.JutulModel, parameters, forces, state0; all = false)
    return (model, parameters, forces, state0)
end

mutable struct AdjointObjectiveHelper
    F
    G
    objective_evaluator
    step_index::Union{Symbol, Int}
    packed_steps::AdjointPackedResult
    cache::Dict{Tuple{DataType, Int64}, Any}
    num_evals::Int64
    function AdjointObjectiveHelper(F, G, packed_steps::AdjointPackedResult)
        return new(F, G, missing, :all, packed_steps, Dict(), 0)
    end
end

function set_objective_helper_step_index!(H::AdjointObjectiveHelper, model, step_index)
    if step_index isa Int
        step_index > 0 || error("Step index must be positive. Got $step_index.")
        step_index <= length(H.packed_steps) || error("Step index $step_index is larger than the number of steps $(length(H.packed_steps)).")
        step_index_for_eval = step_index
    else
        step_index in (:firstlast, :all, :unique_forces) || error("If step_index is a Symbol it must be :firstlast or :all.")
        step_index isa Symbol || error("Step index must be an integer or symbol (:firstlast, :all). Got $step_index.")
        step_index_for_eval = 1
    end
    H.step_index = step_index
    return H.objective_evaluator = Jutul.objective_evaluator_from_model_and_state(H.G, model, H.packed_steps, step_index_for_eval)
end

function (H::AdjointObjectiveHelper)(x)
    packed = H.packed_steps::AdjointPackedResult
    function evaluate(x, ix)
        s0, s, = Jutul.adjoint_step_state_triplet(packed, ix)
        is_sum = H.G isa Jutul.AbstractSumObjective
        H.G::Jutul.AbstractJutulObjective
        H.num_evals += 1
        return evaluate_residual_and_jacobian_for_state_pair(x, s, s0, H.F, H.objective_evaluator, packed, ix, H.cache; is_sum = is_sum)
    end
    if H.step_index isa Symbol
        step_index_sym = H.step_index
        # Loop over multiple steps to get the "extended sparsity". This is a bit
        # of a hack, but it covers the case where there is some change in
        # dynamics/controls at a later step.
        indices_to_eval = get_objective_sparsity_evaluation_steps(packed, step_index_sym)
        step_info = packed.step_infos[1]
        F_of_x = H.F(x, step_info)
        setup = unpack_setup(step_info, missing, F_of_x)
        if setup isa Jutul.JutulCase
            model_0 = setup.model
        else
            model_0 = setup[1]
        end
        v = missing
        for (i, step_index) in enumerate(indices_to_eval)
            set_objective_helper_step_index!(H, model_0, step_index)
            @assert H.step_index == step_index
            tmp = evaluate(x, step_index)
            @. tmp = abs(tmp)
            if i == 1
                v = tmp
            else
                v .+= tmp
            end
        end
        H.step_index = step_index_sym
    else
        v = evaluate(x, H.step_index)
    end
    return v
end

function get_objective_sparsity_evaluation_steps(packed::AdjointPackedResult, step_index_sym)
    if step_index_sym == :all
        indices_to_eval = eachindex(packed.states)
    elseif step_index_sym == :unique_forces
        dt = [step_info[:dt] for step_info in packed.step_infos]
        fmap = Jutul.unique_forces_and_mapping(packed.forces, dt)
        indices_to_eval = map(first, fmap.forces_to_timesteps)
    else
        step_index_sym == :firstlast || error("Unknown step index symbol: $(indices_to_eval).")
        N = length(packed.states)
        indices_to_eval = [1, N]
    end
    return indices_to_eval
end

function evaluate_residual_and_jacobian_for_state_pair(x, state, state0, F, objective_eval::Function, packed_steps::AdjointPackedResult, substep_index::Int, cache = missing; is_sum = true)
    step_info = packed_steps[substep_index].step_info
    dt = step_info[:dt]
    step_index = step_info[:step]
    if is_sum
        case = setup_case(x, F, packed_steps, state0, substep_index)
    else
        case = setup_case(x, F, packed_steps, state0, :all)
    end
    case = reset_context_and_groups(case)
    if step_info[:substep_global] == 1
        state0 = case.state0
    end
    sim = HelperSimulator(case, eltype(x), cache = cache, n_extra = 1)
    forces_for_eval = case.forces
    forces_is_vec = forces_for_eval isa AbstractVector
    if is_sum
        if forces_is_vec
            forces_for_eval = only(forces_for_eval)
        end
        forces_arg = (forces = forces_for_eval,)
    else
        if forces_is_vec
            allforces = case.forces
            forces_for_eval = forces_for_eval[step_index]
        else
            allforces = [forces_for_eval for _ in 1:step_info[:Nstep]]
        end
        forces_arg = (allforces = allforces, forces = forces_for_eval)
    end
    model_residual(
        state, state0, sim,
        forces = forces_for_eval,
        time = step_info[:time],
        dt = dt
    )
    r = sim.storage.r_extended
    s = JutulStorage()
    if sim.model isa Jutul.MultiModel
        for (k, v) in pairs(state)
            if k == :substates
                continue
            end
            s[k] = JutulStorage(v)
        end
    else
        s = JutulStorage(state)
    end
    r[end] = objective_eval(
        case.model, s;
        input_data = case.input_data,
        parameters = case.parameters,
        forces_arg...
    )
    return copy(r)
end

function reset_context_and_groups(case::Jutul.JutulCase)
    model = reset_context_and_groups(case.model)
    return JutulCase(model, case.dt, case.forces, case.state0, case.parameters, case.input_data)
end

function reset_context_and_groups(model::Jutul.MultiModel{label}) where {label}
    new_models = Jutul.OrderedDict()
    for (k, m) in pairs(model.models)
        new_models[k] = reset_context_and_groups(m)
    end
    return MultiModel(new_models, label, cross_terms = model.cross_terms)
end

function reset_context_and_groups(model::Jutul.SimulationModel)
    if model.context != Jutul.DefaultContext()
        model = SimulationModel(
            model.domain, model.system,
            formulation = model.formulation,
            data_domain = model.data_domain,
            extra = model.extra,
            primary_variables = model.primary_variables,
            secondary_variables = model.secondary_variables,
            parameters = model.parameters,
            equations = model.equations
        )
    end
    return model
end
