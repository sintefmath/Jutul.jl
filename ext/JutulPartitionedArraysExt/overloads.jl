function Jutul.simulator_config(sim::PArraySimulator; extra_timing = false, info_level = 1, kwarg...)
    cfg = JutulConfig("Simulator config")
    v = sim.storage.verbose
    main_process_info_level = info_level
    if !v
        info_level = -1
    end
    is_mpi = sim.backend isa Jutul.MPI_PArrayBackend
    is_mpi_win = is_mpi && Sys.iswindows()
    extra_timing = extra_timing && v
    add_option!(cfg, :consolidate_results, true, "Consolidate states after simulation (serially).", types = Bool)
    add_option!(cfg, :delete_on_consolidate, true, "Delete processor states once consolidated.", types = Bool)
    add_option!(cfg, :info_level_parray, main_process_info_level, "Info level for outer printing", types = Int)

    cfg, unused = Jutul.simulator_config!(
        cfg, sim;
        kwarg...,
        info_level = info_level,
        ascii_terminal = is_mpi_win,
        extra_timing = extra_timing,
        output_unused = true
    )
    simulators = sim.storage[:simulators]
    output_pth = cfg[:output_path]
    write_output = !isnothing(output_pth)
    configs = map(simulators) do sim
        sd = sim.executor.data
        rank = sim.executor.rank
        # If output is requested we immediately write the partition to a subdir.
        # This makes consolidation of distributed states easier afterwards.
        if write_output
            np = sd[:number_of_processes]
            if np > 1
                pth = rank_folder(output_pth, rank)
                if !isdir(pth)
                    @assert isa(pth, String)
                    @debug "Creating $pth for output."
                    mkpath(pth)
                end
                jldopen(joinpath(pth, "partition.jld2"), "w") do file
                    file["partition"] = sd[:partition]
                    file["main_partition_label"] = sd[:main_label]
                    file["n_self"] = sd[:n_self]
                    file["n_total"] = sd[:n_total]
                    file["rank"] = rank
                end
            else
                # One process in total - we can write as normal.
                pth = output_pth
            end
        else
            pth = nothing
        end
        subconfig = Jutul.simulator_config(
            sim;
            info_level = -1,
            extra_timing = extra_timing,
            output_path = pth,
            unused...
        )
        subconfig
    end
    add_option!(cfg, :configs, configs, "Configuration for subdomain simulators.")
    return cfg
end


function Jutul.select_linear_solver(sim::PArraySimulator)
    solver = Jutul.select_linear_solver(sim.storage.model)
    if !isa(solver, GenericKrylov)
        p = ILUZeroPreconditioner()
        solver = GenericKrylov(:bicgstab, preconditioner = p)
    end
    return solver
end

function Jutul.set_default_tolerances(sim::PArraySimulator; kwarg...)
    # Should automatically get added for subsimulators
end

function Jutul.initialize_before_first_timestep!(psim::PArraySimulator, first_dT; kwarg...)
    return Jutul.@tic "solve" begin
        Jutul.@tic "secondary variables" map(psim.storage[:simulators]) do sim
            s = Jutul.get_simulator_storage(sim)
            m = Jutul.get_simulator_model(sim)
            Jutul.update_secondary_variables!(s, m)
            nothing
        end
    end
end

function Jutul.check_forces(psim::PArraySimulator, forces::AbstractVector, timesteps; per_step = false)
    map(psim.storage[:simulators], forces) do sim, f
        Jutul.check_forces(sim, f, timesteps; per_step = per_step)
    end
    return nothing
end

function Jutul.reset_state_to_previous_state!(psim::PArraySimulator)
    return map(psim.storage[:simulators]) do sim
        Jutul.reset_state_to_previous_state!(sim)
        nothing
    end
end

function Jutul.update_before_step!(psim::PArraySimulator, dt, forces; kwarg...)
    return map(psim.storage[:simulators], forces) do sim, f
        Jutul.update_before_step!(sim, dt, f; kwarg...)
        nothing
    end
end

function Jutul.update_after_step!(psim::PArraySimulator, dt, forces; kwarg...)
    label = psim.storage[:main_label]
    reports = map(psim.storage[:simulators], forces) do sim, f
        # Ghost cells come after the owned cells and are reported by their owner
        owned = 1:sim.executor.data[:n_self]
        report_cells = isnothing(label) ? owned : Dict(label => owned)
        Jutul.update_after_step!(sim, dt, f; report_cells = report_cells, kwarg...)
    end
    return reduce_variable_change_reports(reports, psim.storage[:variable_change_entries])
end

"""
    variable_change_entries(model)

The (submodel, variable) pairs of the full (not partitioned) `model` whose
variable changes are reported by `update_after_step!`. The submodel is
`nothing` if `model` is not a `MultiModel`. Used to reduce the reports in the
same order on all processes.
"""
function variable_change_entries(model::Jutul.MultiModel)
    return [(m, k) for m in Jutul.submodels_symbols(model) for (_, k) in variable_change_entries(model[m])]
end

function variable_change_entries(model)
    vars = vcat(collect(keys(Jutul.get_primary_variables(model))), collect(keys(Jutul.get_secondary_variables(model))))
    return [(nothing, k) for k in vars]
end

"""
    reduce_variable_change_reports(reports, entries)

Variable change statistics (see `Jutul.variable_change_report`) from
`update_after_step!` reduced over all processes, so that
`VariableChangeTimestepSelector` can be used with `PArraySimulator`. Maxima are
maximized and sums and counts are summed. Each of the (submodel, variable)
`entries` is reduced over the processes where it has statistics, so submodels
that only exist on some processes (e.g. wells) are included. Entries without
statistics on any process are `nothing`, as in the report of a single process.
All entries are reduced together (one sum and one max reduction).
"""
function reduce_variable_change_reports(reports, entries)
    ne = length(entries)
    # Per process: dx sum, x sum, n and 1 if the entry has statistics (summed),
    # dx max and x max (maximized)
    local_sums = map(reports) do r
        v = zeros(4 * ne)
        for (i, (m, k)) in enumerate(entries)
            s = local_variable_change(r, m, k)
            if !isnothing(s)
                v[(4i - 3):4i] .= (s.dx.sum, s.x.sum, s.n, 1)
            end
        end
        v
    end
    local_maxima = map(reports) do r
        v = zeros(2 * ne)
        for (i, (m, k)) in enumerate(entries)
            s = local_variable_change(r, m, k)
            if !isnothing(s)
                v[(2i - 1):2i] .= (s.dx.max, s.x.max)
            end
        end
        v
    end
    sums = allreduce_vector(+, local_sums)
    maxima = allreduce_vector(max, local_maxima)
    out = Jutul.JUTUL_OUTPUT_TYPE()
    for (i, (m, k)) in enumerate(entries)
        if isnothing(m)
            dest = out
        else
            dest = get!(Jutul.JUTUL_OUTPUT_TYPE, out, m)
        end
        if sums[4i] == 0
            dest[k] = nothing
        else
            dest[k] = (
                dx = (sum = sums[4i - 3], max = maxima[2i - 1]),
                x = (sum = sums[4i - 2], max = maxima[2i]),
                n = Int(sums[4i - 1]),
            )
        end
    end
    return out
end

# Element-wise reduction of a vector on each process, result on all processes
function allreduce_vector(op, v::PartitionedArrays.MPIArray)
    return MPI.Allreduce(v.item, op, v.comm)
end

function allreduce_vector(op, v)
    return reduce((a, b) -> op.(a, b), v)
end

# Statistics of variable k (of submodel m) on this process, or nothing
function local_variable_change(r, m, k)
    if !isnothing(m)
        if !haskey(r, m)
            return nothing
        end
        r = r[m]
    end
    return get(r, k, nothing)
end

function Jutul.get_output_state(psim::PArraySimulator)
    state = map(psim.storage.simulators) do sim
        Jutul.get_output_state(sim.storage, sim.model)
    end
    return state
end

function Jutul.store_output!(states, reports, step, psim::PArraySimulator, config, report; substates = missing)
    subsims = psim.storage.simulators
    subconfigs = config[:configs]
    # TODO: Deal with substates for PArray.
    return map(subsims, subconfigs) do sim, cfg
        Jutul.store_output!(states, reports, step, sim, cfg, report)
    end
end


function Jutul.forces_for_timestep(psim::PArraySimulator, forces::Vector, timesteps, step_index; per_step = true)
    force_for_step = map(psim.storage.simulators, forces) do sim, f
        if per_step
            f = f[step_index]
        end
        Jutul.forces_for_timestep(sim, f, timesteps, step_index)
    end
    return force_for_step
end

function Jutul.forces_for_timestep(psim::PArraySimulator, forces::Union{MPIArray, DebugArray, AbstractDict, Nothing, NamedTuple}, timesteps, step_index; per_step = false)
    subforces = map(psim.storage.simulators, forces) do sim, f
        Jutul.forces_for_timestep(sim, f, timesteps, step_index)
    end
    return subforces
end

function Jutul.perform_step!(
        simulator::PArraySimulator, dt, forces, config;
        solve = true,
        iteration = 1,
        executor = Jutul.default_executor(),
        relaxation = 1.0,
        vararg...
    )
    s = simulator.storage
    simulators = s.simulators
    np = s.number_of_processes
    configs = config[:configs]
    reports = map(simulators, configs, forces) do sim, config, f
        return Jutul.perform_step_per_process_initial_update!(
            sim, dt, f, config,
            update_secondary = true,
            executor = Jutul.simulator_executor(sim),
            iteration = iteration
        )
    end
    if haskey(s, :distributed_primary_variables)
        Jutul.parray_synchronize_primary_variables(simulator)
    end
    out = map(simulators, configs, forces, reports) do sim, config, f, rep
        t_s = get(rep, :secondary_time, 0.0)
        e, conv, rep = perform_step!(
            sim, dt, f, config;
            iteration = iteration,
            solve = false,
            report = rep,
            update_secondary = false,
            executor = Jutul.simulator_executor(sim),
            relaxation = relaxation,
            vararg...
        )
        if haskey(rep, :secondary_time)
            rep[:secondary_time] += t_s
        else
            rep[:secondary_time] = t_s
        end
        # Scaled error sum of this process, used to select the nonlinear relaxation
        if haskey(rep, :errors) && !isnothing(rep[:errors])
            error_sum = Jutul.error_sum_scaled(Jutul.get_simulator_model(sim), rep[:errors])
        else
            error_sum = 0.0
        end
        return (e, Int(conv), error_sum, Int(haskey(rep, :failure_exception)))
    end
    errors, converged, error_sums, failures = tuple_of_arrays(out)
    # A failed step on any process (e.g. failed local solves in NLDD with
    # subdomain_failure_cuts) fails the step on all processes.
    any_failure = reduce(+, failures, init = 0) > 0

    nconverged = sum(converged)
    all_processes_converged = nconverged == np
    max_error = reduce(max, errors, init = 0)
    total_error_sum = reduce(+, error_sums, init = 0.0)

    parray_print_convergence_status(simulator, config, reports, converged, iteration, config[:max_nonlinear_iterations], nconverged, np)
    all_processes_converged = all_processes_converged && !any_failure
    should_solve = solve && !all_processes_converged && !any_failure
    report = Jutul.setup_ministep_report(converged = all_processes_converged, solved = should_solve)
    if any_failure
        report[:failure_exception] = "Step failed on at least one process"
    end
    report[:error_sum_scaled] = total_error_sum
    map(reports) do subrep
        for k in [:secondary_time, :equations_time, :linear_system_time, :convergence_time]
            report[k] += subrep[k]
        end
        nothing
    end
    # Proceed to linear solve
    if should_solve
        try
            t_solved = @elapsed ok, n, res = parray_linear_solve!(simulator, config[:linear_solver])
            t_update = @elapsed map(simulators) do sim
                Jutul.update_primary_variables!(
                    Jutul.get_simulator_storage(sim),
                    Jutul.get_simulator_model(sim);
                    relaxation = relaxation
                )
                nothing
            end
            report[:linear_solver] = res
            report[:linear_solve_time] = t_solved
            report[:update_time] = t_update
            report[:linear_iterations] = n
        catch e
            if config[:failure_cuts_timestep] && !(e isa InterruptException)
                if config[:info_level] > 0
                    @warn "Exception occured in solve: $e. Attempting to cut time-step since failure_cuts_timestep = true."
                end
                report[:failure_exception] = e
            else
                rethrow(e)
            end
        end
    end
    report[:update] = missing
    return (max_error, all_processes_converged, report)
end

function Jutul.select_nonlinear_relaxation(sim::PArraySimulator, rel_type::Jutul.SimpleRelaxation, reports, ω)
    # Same as for a single process, using the error sum over all processes so
    # that all processes select the same relaxation.
    if length(reports) > 1
        (; tol, dw_decrease, dw_increase, w_max, w_min) = rel_type
        e_old = reports[end - 1][:error_sum_scaled]
        e_new = reports[end][:error_sum_scaled]
        if (e_old - e_new) / max(e_old, 1.0e-20) < tol
            ω = ω - dw_decrease
        else
            ω = ω + dw_increase
        end
        ω = clamp(ω, w_min, w_max)
    end
    return ω
end

function parray_print_convergence_status(simulator, config, reports, converged, iteration, maxits, nconverged, np)
    s = simulator.storage
    info_level = config[:info_level_parray]
    if s.verbose && info_level > 1
        if nconverged == np
            msg = "All"
        else
            msg = "$nconverged/$np"
        end
        Jutul.jutul_message("It $(iteration - 1)/$maxits", "$msg processes converged.", color = :cyan)
    end
    return if info_level > 2
        # These get printed on all processes with a barrier. Performance cost to
        # barriers, and potentially a lot of output being printed.
        comm = s[:comm]
        rank_sz = MPI.Comm_size(comm)
        self_rank = MPI.Comm_rank(comm) + 1
        for rank in 1:rank_sz
            MPI.Barrier(comm)
            sim_ctr = 1
            map(reports) do report
                if rank == self_rank
                    jutul_message("Process $rank/$rank_sz", "Convergence for simulator $sim_ctr", color = :light_cyan)
                    Jutul.get_convergence_table(report[:errors], info_level, iteration, config)
                    sim_ctr += 1
                end
            end
        end
    end
end

function Jutul.post_update_linearized_system!(linearized_system, executor::PArrayExecutor, storage, model)
    lsys = linearized_system[1, 1]
    r = lsys.r
    n_self = executor.data[:n_self]
    return unit_diagonalize!(r, lsys.jac, n_self)
end

function Jutul.retrieve_output!(sim::PArraySimulator, states, reports, config, n)
    np = sim.storage[:number_of_processes]
    is_main = sim.storage[:is_main_process]
    pth = config[:output_path]
    comm = sim.storage[:comm]
    # Main processor is responsible for consolidating output.
    if config[:consolidate_results]
        MPI.Barrier(comm)
        if np > 1 && is_main && pth isa String
            Jutul.consolidate_distributed_results_on_disk!(pth, np, 1:n, cleanup = config[:delete_on_consolidate], verbose = config[:info_level] > 0)
        end
        MPI.Barrier(comm)
    end
    states, reports = Jutul.retrieve_output!(states, reports, config, n, read_states = config[:output_states] && is_main)
    return (states, reports)
end

function Jutul.simulator_reports_per_step(psim::PArraySimulator)
    if psim.backend isa MPI_PArrayBackend
        n = 0
        map(psim.storage[:simulators]) do s
            n += 1
        end
    else
        n = 1
    end
    return n
end
