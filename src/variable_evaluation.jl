export sort_secondary_variables!, build_variable_graph
export @jutul_secondary
export secondary_scheme

"""
    secondary_scheme(model)
    secondary_scheme(context::JutulContext)

Select how secondary variables are evaluated. The model method defaults to its
context and can be specialized for application models. Contexts accept the
`secondary_scheme` keyword with these values:

- `:flat` (default): one contiguous batch per CPU worker or one kernel per variable.
- `:fused`: evaluate variables together on each entity using CPU tiles of
  `minbatch(context)` entities or one kernel per entity type. Dependencies must
  be entity-local.
- `:strided`: spread up to four batches per worker across the entities to
  balance spatially uneven property costs on the CPU.

The context's choice is obtained through [`context_secondary_scheme`](@ref).
"""
secondary_scheme(model) = context_secondary_scheme(model.context)

"""
Designate the function as updating a secondary variable.

A generic evaluator is then defined, together with a function for getting the
dependencies of that function upon the state. This is most easily documented
with an example. If we define the following function annotated with the macro
when updating the array containing the values of `MyVarType` realized for some
model:
```julia
@jutul_secondary function some_fn!(target, var::MyVarType, model, a, b, c, ix)
    for i in ix
        target[i] = a[i] + b[i] / c[i]
    end
end
```

The purpose of the macro is to translate this into two functions. The first
defines for the dependencies of the function with respect to the fields of the
state (primary variables, secondary variables and parameters):
```julia
function get_dependencies(var::MyVarType, model)
   return (:a, :b, :c)
end
```
The second function defines a generic version that takes in state, and
automatically expands the set of dependencies into `getfield` calls.
```julia
function update_secondary_variable!(array_target, var::MyVarType, model, state, ix)
    some_fn!(array_target, var, model, state.a, state.b, state.c, ix)
end
```
Note that the input names of arguments 4 to end-1 matter, as these will be
fetched from state, exactly as written.
"""
macro jutul_secondary(ex)
    def = splitdef(ex)
    args = def[:args]
    # Define filters to strip the type spec (if any)
    function myfilter(x::Symbol)
        return x
    end
    function myfilter(x::Expr)
        return x.args[1]
    end

    deps = tuple(map(myfilter, args[4:(end - 1)])...)
    # Pick variable + model
    variable_sym = args[2]
    model_sym = args[3]
    @debug "Building evaluator for $variable_sym"

    # Define get_dependencies function
    dep_def = deepcopy(def)
    # We use the fully qualified name of Jutul here and in update_secondary_variable
    # Note that this will not work if the user imports Jutul with an alias (import x as y)
    dep_def[:name] = :(Jutul.get_dependencies)
    dep_def[:args] = [variable_sym, model_sym]
    dep_def[:body] = deps
    ex_dep = combinedef(dep_def)
    # Define update_as_secondary! function
    upd_def = deepcopy(def)
    upd_def[:name] = :(Jutul.update_secondary_variable!)
    upd_def[:args] = [:array_target, variable_sym, model_sym, :state, :ix]
    # value, var, model, arg1, arg2
    tmp = "$(def[:name])(array_target, "
    tmp *= String(myfilter(variable_sym))
    tmp *= ", "
    tmp *= String(myfilter(model_sym))

    for s in deps
        tmp *= ", state." * String(s)
    end
    tmp *= ", ix)"
    upd_def[:body] = Meta.parse(tmp)
    ex_upd = combinedef(upd_def)

    return quote
        $ex
        $ex_dep
        $ex_upd
    end |> esc
end

function update_secondary_variables!(storage, model)
    vars = storage.variable_definitions.secondary_variables
    return update_secondary_variables_state!(
        evaluation_state(storage), model, vars
    )
end

function update_secondary_variables!(storage, model, is_state0::Bool)
    if is_state0
        s = evaluation_state0(storage)
    else
        s = evaluation_state(storage)
    end
    vars = storage.variable_definitions.secondary_variables
    return update_secondary_variables_state!(s, model, vars)
end


"""
    evaluate_all_secondary_variables(model, state, parameters = setup_parameters(x))

Convenience function to get a state with all secondary variables evaluated given
a model and a state (not 100% necessarily efficiently).
"""
function evaluate_all_secondary_variables(x::SimulationModel, state, parameters = setup_parameters(x))
    Jutul.sort_secondary_variables!(x)
    state = setup_state!(deepcopy(state), x, state)
    state = JutulStorage(merge!(state, parameters))
    Jutul.update_secondary_variables_state!(state, x)
    return Jutul.data(state)
end

function update_secondary_variables_state!(state, model, vars = model.secondary_variables)
    ctx = model.context
    scheme = check_secondary_scheme(secondary_scheme(model))
    var_pairs = pairs(vars)
    if scheme == :fused
        update_secondary_variable_tiles!(state, model, NamedTuple(var_pairs))
    elseif ctx isa KernelAbstractionsContext && ctx.use_kernels_for_secondary
        scheme == :flat || throw(ArgumentError("secondary_scheme=$scheme requires host evaluation on a CPU backend"))
        wait_each = timeit_debug_enabled()
        # Kernels launched by this task are ordered. Keep individual waits for
        # detailed timings, which need to measure execution as well as launch.
        for (symbol, _) in var_pairs
            @tic "$symbol" begin
                KernelExecution.secondary_variable_loop!(
                    state, model, symbol, ctx; do_wait = wait_each
                )
            end
        end
        if !wait_each && !isempty(var_pairs)
            synchronize(ctx)
        end
    elseif length(var_pairs) > 0
        # Determine batch size from the first variable only
        _, first_var = first(var_pairs)
        K = number_of_entities(model, first_var)
        mb = minbatch(ctx)
        N = nthreads(ctx)
        if scheme == :strided
            # PR #385: spread each worker over up to four batches. Divide first
            # in the threshold check to support minbatch == typemax(Int).
            if K ÷ mb < 2
                N_batches = 1
            else
                N_batches = clamp(4K ÷ mb, 1, 4N)
            end
        else
            N_batches = clamp(K ÷ mb, 1, N)
        end
        tt = thread_type(ctx)
        # We can either skip threads and use @tic or we can use threads and skip
        # detailed timing.
        if N_batches == 1 || tt == :serial
            for (symbol, var) in var_pairs
                @tic "$symbol" begin
                    v = state[symbol]
                    ix = entity_eachindex(v)
                    update_secondary_variable!(v, var, model, state, ix)
                end
            end
        else
            function batch_update(i)
                for (symbol, var) in var_pairs
                    v = state[symbol]
                    ix = entity_eachindex(v, i, N_batches)
                    update_secondary_variable!(v, var, model, state, ix)
                end
                return
            end
            if scheme == :strided
                threaded_loop(t -> foreach(batch_update, t:N:N_batches), min(N, N_batches), tt)
            else
                threaded_loop(batch_update, N_batches, tt)
            end
        end
    end
    return state
end

function update_secondary_variable_tiles!(state, model, vars::NamedTuple)
    for entity in unique(map(associated_entity, values(vars)))
        names = filter(name -> associated_entity(vars[name]) == entity, keys(vars))
        group = vars[names]
        count = number_of_entities(model, first(values(group)))
        update_secondary_variable_tiles!(state, model, group, count)
    end
    return nothing
end

function update_secondary_variable_tiles!(state, model, vars::NamedTuple{names}, count) where {names}
    count == 0 && return nothing
    ctx = model.context
    variable_names = map(Val, names)
    if ctx isa KernelAbstractionsContext && ctx.use_kernels_for_secondary
        return KernelExecution.fused_secondary_variable_loop!(state, model, vars, variable_names, count, ctx)
    end
    tiles = cld(count, minbatch(ctx))
    workers = min(tiles, nthreads(ctx), max(1, count ÷ minbatch(ctx)))
    function update_worker(worker)
        for tile in load_balanced_interval(worker, tiles, workers)
            indices = load_balanced_interval(tile, count, tiles)
            foreach(variable_names) do name
                update_secondary_variable_tile!(state, model, vars, name, indices)
            end
        end
        return
    end
    threaded_loop(update_worker, workers, thread_type(ctx))
    return nothing
end

@inline function update_secondary_variable_tile!(state, model, vars, ::Val{name}, indices) where {name}
    update_secondary_variable!(state[name], vars[name], model, state, indices)
    return nothing
end

# Initializers
function select_secondary_variables!(model)
    svars = model.secondary_variables
    select_secondary_variables!(svars, model.domain, model)
    select_secondary_variables!(svars, model.system, model)
    return select_secondary_variables!(svars, model.formulation, model)
end


function select_primary_variables!(model::SimulationModel)
    pvars = model.primary_variables
    select_primary_variables!(pvars, model.domain, model)
    select_primary_variables!(pvars, model.system, model)
    return select_primary_variables!(pvars, model.formulation, model)
end

function select_parameters!(model::SimulationModel)
    prm = model.parameters
    select_parameters!(prm, model.domain, model)
    select_parameters!(prm, model.system, model)
    return select_parameters!(prm, model.formulation, model)
end

function select_equations!(model::SimulationModel)
    eqs = model.equations
    select_equations!(eqs, model.domain, model)
    select_equations!(eqs, model.system, model)
    return select_equations!(eqs, model.formulation, model)
end

function select_minimum_output_variables!(model)
    # Minimum is always all primary variables (for restarting) plus anything added
    outputs = model.output_variables
    for k in keys(model.primary_variables)
        push!(outputs, k)
    end
    select_minimum_output_variables!(outputs, model.domain, model)
    select_minimum_output_variables!(outputs, model.system, model)
    return select_minimum_output_variables!(outputs, model.formulation, model)
end

select_minimum_output_variables!(outputs, ::Any, model) = nothing

function ensure_model_consistency!(model)
    return model
end

function sort_variables!(model, type = :primary)
    if type == :all
        sort_variables!(model, :primary)
        sort_variables!(model, :secondary)
        sort_variables!(model, :parameters)
    else
        if type == :secondary
            sort_secondary_variables!(model)
        else
            # Alphabetical sorting by entity name
            vars = get_variables_by_type(model, type)
            sort!(vars, by = x -> "$(associated_entity(vars[x]))")
        end
    end
    return model
end

"""
Get dependencies of variable when viewed as a secondary variable. Normally autogenerated with @jutul_secondary
"""
function get_dependencies(svar, model)
    return tuple()
end

export update_secondary_variable!
"""
Update a secondary variable. Normally autogenerated with @jutul_secondary
"""
function update_secondary_variable!(x, var, model, state, ix = entity_eachindex(x))
    error("update_secondary_variable! not implemented for $(typeof(var)).")
end

function map_level(primary_variables, secondary_variables, output_level)
    pkeys = [i for i in keys(primary_variables)]
    skeys = [i for i in keys(secondary_variables)]
    return if output_level == :all
        out = vcat(pkeys, skeys)
    elseif output_level == :primary_variables
        out = pkeys
    elseif output_level == :secondary_variables
        out = skeys
    else
        out = [output_level]
    end
end

function select_output_variables!(model, output_level = :primary_variables)
    select_minimum_output_variables!(model)
    outputs = model.output_variables
    if !isnothing(output_level)
        if isa(output_level, Symbol)
            output_level = [output_level]
        end
        for levels in output_level
            mapped = map_level(model.primary_variables, model.secondary_variables, levels)
            for v in mapped
                push!(outputs, v)
            end
        end
    end
    return unique!(outputs)
end

function sort_secondary_variables!(model::JutulModel)
    # Do nothing for general case.
end

function build_variable_graph(model, primary = model.primary_variables, secondary = model.secondary_variables, param = model.parameters; to_graph = false)
    edges = []
    nodes = Vector{Symbol}()
    for key in keys(primary)
        push!(nodes, key)
        push!(edges, []) # No dependencies for primary variables.
    end
    for key in keys(param)
        push!(nodes, key)
        push!(edges, []) # No dependencies for parameters - they are static.
    end
    for (key, var) in pairs(secondary)
        dep = get_dependencies(var, model)
        push!(nodes, key)
        push!(edges, dep)
    end
    if to_graph
        n = length(nodes)
        graph = SimpleDiGraph(n)
        for (i, edge) in enumerate(edges)
            for d in edge
                pos = findall(nodes .== d)
                @assert length(pos) == 1 "Symbol $d must appear exactly once in secondary variables or parameters, found $(length(pos)) entries. Declared secondary/parameters:\n $nodes. Declared dependencies:\n $edges"
                add_edge!(graph, i, pos[])
            end
        end
        return (graph = reverse(graph), nodes = nodes, edges = edges)
    else
        return (nodes, edges)
    end
end

function sort_secondary_variables!(model::SimulationModel)
    primary = model.primary_variables
    secondary = model.secondary_variables
    param = model.parameters

    skeys = keys(secondary)
    isect = intersect(keys(primary), skeys)
    if length(isect) > 0
        error("$isect found in both primary and secondary variables.")
    end
    isect = intersect(keys(primary), keys(param))
    if length(isect) > 0
        error("$isect found in both primary variables and parameters.")
    end
    isect = intersect(keys(param), skeys)
    if length(isect) > 0
        error("$isect found in both parameters and secondary variables.")
    end
    nodes, edges = build_variable_graph(model, primary, secondary, param)
    order = sort_symbols(nodes, edges)
    @debug "Variable ordering determined: $(nodes[order])"
    np = length(primary) + length(param)
    for i in 1:np
        @assert order[i] <= np "Primary variables and parameters should come in the first $np entries in ordering. Something is very wrong."
    end
    # Skip primary variable indices - these always come first.
    order = order[order .> np]
    # Offset by primary variables
    @. order -= np
    # Remove and re-add in evaluation order
    skeys = collect(skeys)
    svar_old = copy(secondary)
    for k in skeys
        delete!(secondary, k)
    end
    for i in order
        k = skeys[i]
        secondary[k] = svar_old[k]
    end
    return model
end

function sort_symbols(symbols, deps)
    @assert length(symbols) == length(deps)
    n = length(symbols)
    graph = SimpleDiGraph(n)
    for (i, dep) in enumerate(deps)
        for d in dep
            pos = findall(symbols .== d)
            if length(pos) != 1
                println("Symbol $d must appear exactly once in secondary variables or parameters, found $(length(pos)) entries. Dependencies on $d:")
                for (si, di) in zip(symbols, deps)
                    if d in di
                        println("$si depends on $di")
                    end
                end
                error("Unable to continue.")
            end
            add_edge!(graph, i, pos[])
        end
    end
    return reverse(topological_sort_by_dfs(graph))
end
