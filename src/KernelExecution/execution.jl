const KASimulationModel = SimulationModel{<:Any, <:Any, <:Any, <:KernelAbstractionsContext}

function update_values!(
        v::AbstractArray{T}, next::AbstractArray{S},
        context::KernelAbstractionsContext
    ) where {T <: Real, S <: Real}
    # Inputs supplied to reset_variables! commonly live in CPU memory. Move
    # them to the execution backend before launching the value-preserving
    # update kernel; GPU kernels cannot index the host array directly.
    next_backend = Adapt.adapt(context, next)
    preserve_partials = Val(
        eltype(v) <: ForwardDiff.Dual &&
            eltype(next_backend) <: Real && eltype(v) !== eltype(next_backend) &&
            unpack_tag(v) isa JutulEntity
    )
    strip_partials = Val(
        eltype(v) <: AbstractFloat &&
            eltype(next_backend) <: ForwardDiff.Dual
    )
    if strip_partials isa Val{true}
        unpack_tag(next_backend)::JutulEntity
    end
    function update(i)
        @inbounds old = v[i]
        @inbounds new = next_backend[i]
        new = updated_state_value(old, new, preserve_partials, strip_partials)
        @inbounds v[i] = new
        return nothing
    end
    threaded_loop_minbatch(update, length(v), context)
    return v
end

function replace_values!(old, updated, context::KernelAbstractionsContext)
    for field in keys(old)
        if haskey(updated, field)
            next = Adapt.adapt(context, updated[field])
            update_values!(old[field], next, context)
        end
    end
    return nothing
end

mutable struct GPUTransferCache
    owner::Union{Nothing, Task}
    arrays::Union{Nothing, IdDict{Any, Any}}
end

const GPU_TRANSFER_CACHE = ScopedValues.ScopedValue{Union{Nothing, GPUTransferCache}}(nothing)

function with_gpu_transfer_cache(f)
    cache = GPUTransferCache(current_task(), IdDict{Any, Any}())
    try
        return ScopedValues.with(f, GPU_TRANSFER_CACHE => cache)
    finally
        # Child tasks can inherit the scope and outlive the simulator transfer.
        cache.arrays = nothing
        cache.owner = nothing
    end
end

# Adapt's structural rules reach this method at the backing arrays, including
# when the same storage is reached through different views or model fields.
function Adapt.adapt_storage(
        ctx::KernelAbstractionsContext,
        a::AbstractArray{T}
    ) where {T}
    target_type = ka_storage_eltype(ctx, T)
    cache = GPU_TRANSFER_CACHE[]
    # Only the transfer task uses the cache, even when a child inherits the scope.
    if isnothing(cache) || cache.owner !== current_task()
        return adapt_array_storage(ctx.backend, a, target_type)
    end
    # IdDict compares the source by object identity. The backend and target
    # element type distinguish copies needed at different solver precisions.
    return get!(cache.arrays, (a, ctx.backend, target_type)) do
        adapt_array_storage(ctx.backend, a, target_type)
    end
end

function adapt_array_storage(backend, a::AbstractArray{T}, ::Type{S}) where {T, S}
    # Device arrays cannot safely own elements with references to host-managed
    # storage. Keep such arrays on the host; AssembleOnDevice submodels use
    # them only during host evaluation and transfer their numeric products.
    if S === T
        converted = a
    else
        converted = similar(a, S)
        map!(value -> convert(S, value), converted, a)
    end
    if isbitstype(S)
        return Adapt.adapt(backend, converted)
    else
        return converted
    end
end
Adapt.adapt_storage(::KernelAbstractionsContext, a::AbstractArray{Symbol}) = Tuple(a)
transfer(ctx::KernelAbstractionsContext, x::AbstractArray) = Adapt.adapt(ctx, x)
backend_to_host(::KernelAbstractionsContext, x) = Adapt.adapt(Array, x)

ka_storage_eltype(::KernelAbstractionsContext, ::Type{T}) where {T} = T
ka_storage_eltype(ctx::KernelAbstractionsContext, ::Type{T}) where {T <: AbstractFloat} =
    float_type(ctx)
ka_storage_eltype(::KernelAbstractionsContext, ::Type{Bool}) = Bool
ka_storage_eltype(ctx::KernelAbstractionsContext, ::Type{T}) where {T <: Integer} =
    index_type(ctx)
ka_storage_eltype(ctx::KernelAbstractionsContext, ::Type{Complex{T}}) where {T} =
    Complex{ka_storage_eltype(ctx, T)}
ka_storage_eltype(
    ctx::KernelAbstractionsContext,
    ::Type{ForwardDiff.Dual{Tag, T, N}}
) where {Tag, T, N} =
    ForwardDiff.Dual{Tag, ka_storage_eltype(ctx, T), N}
function ka_storage_eltype(
        ctx::KernelAbstractionsContext,
        ::Type{T}
    ) where {T <: StaticArray}
    return StaticArrays.similar_type(T, ka_storage_eltype(ctx, eltype(T)))
end

adapt_interpolation_lookup(to, ::Missing, ::Type{T}) where {T} = missing

function adapt_interpolation_lookup(to, lookup, ::Type{T}) where {T}
    adapted = Adapt.adapt(to, lookup)
    return (
        x0 = convert(T, adapted.x0),
        dx = convert(T, adapted.dx), n = adapted.n,
    )
end

function Adapt.adapt_structure(to, interpolant::LinearInterpolant)
    X = Adapt.adapt(to, interpolant.X)
    return LinearInterpolant(
        X,
        Adapt.adapt(to, interpolant.F),
        adapt_interpolation_lookup(to, interpolant.lookup, eltype(X))
    )
end

function Adapt.adapt_structure(to, interpolant::BilinearInterpolant)
    X = Adapt.adapt(to, interpolant.X)
    Y = Adapt.adapt(to, interpolant.Y)
    return BilinearInterpolant(
        X,
        Y,
        Adapt.adapt(to, interpolant.F),
        adapt_interpolation_lookup(to, interpolant.lookup_x, eltype(X)),
        adapt_interpolation_lookup(to, interpolant.lookup_y, eltype(Y))
    )
end

function Adapt.adapt_structure(to, flow::PotentialFlow{AD}) where {AD}
    return PotentialFlow(
        Adapt.adapt(to, flow.kgrad),
        Adapt.adapt(to, flow.upwind),
        Adapt.adapt(to, flow.half_face_map);
        ad = AD
    )
end

function Adapt.adapt_structure(to, g::CartesianMesh)
    # Tags are setup-time metadata backed by dictionaries. Numerical kernels
    # only need the dimensions, cell sizes and origin.
    return CartesianMesh(
        g.dims,
        Adapt.adapt(to, g.deltas),
        Adapt.adapt(to, g.origin),
        nothing
    )
end

function Adapt.adapt_structure(to, d::DiscretizedDomain)
    if d.entities isa EntityCounter
        entities = d.entities
    else
        entities = EntityCounter(d.entities)
    end
    return DiscretizedDomain(
        Adapt.adapt(to, d.representation),
        Adapt.adapt(to, d.discretizations),
        entities,
        Adapt.adapt(to, d.global_map)
    )
end

function Adapt.adapt_structure(to, d::TwoPointPotentialFlowHardCoded)
    return TwoPointPotentialFlowHardCoded(
        d.gravity,
        Adapt.adapt(to, d.conn_pos),
        Adapt.adapt(to, d.conn_data)
    )
end

function Adapt.adapt_structure(to, eq::ConservationLaw{C, T, FT, N}) where {C, T, FT, N}
    return ConservationLaw(
        Adapt.adapt(to, eq.flow_discretization), C, N;
        flux = Adapt.adapt(to, eq.flux_type)
    )
end

function Adapt.adapt_structure(to, c::CompactAutoDiffCache)
    entries = Adapt.adapt(to, c.entries)
    positions = Adapt.adapt(to, c.jacobian_positions)
    return CompactAutoDiffCache{typeof(c.equations_per_entity), eltype(entries)}(
        entries, c.entity, positions,
        c.equations_per_entity, c.number_of_entities, c.npartials
    )
end

function Adapt.adapt_structure(
        to,
        c::GenericAutoDiffCache{N, E, T}
    ) where {N, E, T}
    entries = Adapt.adapt(to, c.entries)
    vpos = Adapt.adapt(to, c.vpos)
    variables = Adapt.adapt(to, c.variables)
    positions = Adapt.adapt(to, c.jacobian_positions)
    diagonal = Adapt.adapt(to, c.diagonal_positions)
    variable_map = Adapt.adapt(to, c.variable_map)
    return GenericAutoDiffCache{N, E, eltype(entries)}(
        entries, vpos, variables, positions, diagonal,
        c.number_of_entities_target, c.number_of_entities_source, variable_map
    )
end

function Adapt.adapt_structure(to, s::ConservationLawTPFAStorage)
    return ConservationLawTPFAStorage(
        Adapt.adapt(to, s.accumulation),
        s.accumulation_symbol,
        Adapt.adapt(to, s.half_face_flux_cells),
        Adapt.adapt(to, s.half_face_flux_faces),
        nothing,
        Adapt.adapt(to, s.fused_equation_assembly)
    )
end

function Adapt.adapt_structure(
        to,
        fused::FusedEquationAssemblyStorage{T}
    ) where {T}
    return FusedEquationAssemblyStorage{T}(
        Adapt.adapt(to, fused.jacobian_positions),
        Adapt.adapt(to, fused.timestep)
    )
end

function Adapt.adapt_structure(
        ctx::KernelAbstractionsContext,
        fused::FusedEquationAssemblyStorage{T}
    ) where {T}
    target_type = ka_storage_eltype(ctx, T)
    return FusedEquationAssemblyStorage{target_type}(
        Adapt.adapt(ctx, fused.jacobian_positions),
        Adapt.adapt(ctx, fused.timestep)
    )
end

function Adapt.adapt_structure(
        ctx::KernelAbstractionsContext,
        s::ConservationLawTPFAStorage
    )
    accumulation = Adapt.adapt(ctx, s.accumulation)
    can_fuse = ctx.reduce_memory && isnothing(s.half_face_flux_faces)
    if can_fuse
        if ismissing(s.half_face_flux_cells)
            fused = Adapt.adapt(ctx, s.fused_equation_assembly)
        else
            cell_flux = s.half_face_flux_cells
            entry_type = ka_storage_eltype(ctx, eltype(cell_flux.entries))
            fused = FusedEquationAssemblyStorage{entry_type}(
                Adapt.adapt(ctx, cell_flux.jacobian_positions),
                Adapt.adapt(ctx, [zero(float_type(ctx))])
            )
        end
        cell_flux = missing
        face_flux = nothing
    else
        if ismissing(s.half_face_flux_cells)
            throw(
                ArgumentError(
                    "Cannot reconstruct TPFA half-face flux storage from fused assembly storage"
                )
            )
        end
        cell_flux = Adapt.adapt(ctx, s.half_face_flux_cells)
        face_flux = Adapt.adapt(ctx, s.half_face_flux_faces)
        fused = nothing
    end
    return ConservationLawTPFAStorage(
        accumulation, s.accumulation_symbol, cell_flux, face_flux, nothing,
        fused
    )
end

function Adapt.adapt_structure(to, state::LocalStateAD{T, I, E}) where {T, I, E}
    adapted = Adapt.adapt(to, getfield(state, :data))
    return LocalStateAD{typeof(adapted), I, E}(getfield(state, :index), adapted)
end

function Adapt.adapt_structure(to, state::ValueStateAD)
    return ValueStateAD(Adapt.adapt(to, getfield(state, :data)))
end

function Adapt.adapt_structure(to, state::MultiModelLocalStateAD{T, I, E}) where {T, I, E}
    adapted = Adapt.adapt(to, getfield(state, :data))
    return MultiModelLocalStateAD{typeof(adapted), I, E}(
        getfield(state, :symbol), getfield(state, :index), adapted
    )
end

function Adapt.adapt_structure(to, perspective::LocalPerspectiveAD)
    return LocalPerspectiveAD(
        Adapt.adapt(to, getfield(perspective, :data)),
        getfield(perspective, :index)
    )
end

function Adapt.adapt_structure(ctx::KernelAbstractionsContext, A::StaticSparsityMatrixCSR)
    nzval = Adapt.adapt(ctx, nonzeros(A))
    colval = Adapt.adapt(ctx, colvals(A))
    rowptr = Adapt.adapt(ctx, A.rowptr)
    if is_cpu_backend(ctx)
        execution_size = minbatch(ctx)
    else
        execution_size = workgroupsize(ctx)
    end
    return StaticSparsityMatrixCSR(
        nzval, colval, rowptr, size(A, 1), size(A, 2), ctx.backend;
        nthreads = is_cpu_backend(ctx) ? nthreads(ctx) : 1,
        minbatch = execution_size,
        thread_type = is_cpu_backend(ctx) ? :batch : :serial,
        use_vendor_linalg = ctx.use_vendor_linalg
    )
end

function adapt_linearized_jacobian(ctx, lsys::LinearizedSystem)
    if !(lsys.jac isa StaticSparsityMatrixCSR)
        throw(
            ArgumentError(
                "KernelAbstractions transfer requires a CPU simulator built with ParallelCSRContext"
            )
        )
    end
    jac = Adapt.adapt(ctx, lsys.jac)
    nz = nonzeros(jac)
    original_buffer = lsys.jac_buffer
    buffer_eltype = ka_storage_eltype(ctx, eltype(original_buffer))
    if buffer_eltype == eltype(nz)
        jac_buffer = size(original_buffer) == size(nz) ? nz : reshape(nz, size(original_buffer))
    else
        buffer = reinterpret(reshape, buffer_eltype, nz)
        # Keep CPU block storage linear for all assembly paths.
        jac_buffer = Jutul.jacobian_fill_buffer(reshape(buffer, size(original_buffer)))
    end
    return jac, jac_buffer
end

function Adapt.adapt_structure(ctx::KernelAbstractionsContext, lsys::LinearizedSystem)
    jac, jac_buffer = adapt_linearized_jacobian(ctx, lsys)
    r_buffer = Adapt.adapt(ctx, lsys.r_buffer)
    dx_buffer = Adapt.adapt(ctx, lsys.dx_buffer)
    if lsys.r === lsys.r_buffer
        r = r_buffer
    else
        r = Adapt.adapt(ctx, lsys.r)
    end
    if lsys.dx === lsys.dx_buffer
        dx = dx_buffer
    else
        dx = Adapt.adapt(ctx, lsys.dx)
    end
    return LinearizedSystem(jac, r, dx, jac_buffer, r_buffer, dx_buffer, lsys.matrix_layout)
end

function Adapt.adapt_structure(
        ctx::KernelAbstractionsContext,
        block::LinearizedBlock{R, C}
    ) where {R, C}
    jac = Adapt.adapt(ctx, block.jac)
    nz = nonzeros(jac)
    buffer_eltype = ka_storage_eltype(ctx, eltype(block.jac_buffer))
    if eltype(nz) == buffer_eltype && length(nz) == length(block.jac_buffer)
        jac_buffer = nz
    else
        throw(
            ArgumentError(
                "KernelAbstractions transfer does not yet support block-valued off-diagonal Jacobians"
            )
        )
    end
    return LinearizedBlock(
        jac, jac_buffer, block.rowcol_block_size, R(), C(), Val(:assembled)
    )
end

function Adapt.adapt_structure(ctx::KernelAbstractionsContext, lsys::MultiLinearizedSystem)
    function backend_vector_alias(original, original_buffer, adapted_buffer)
        buffer = reshape(adapted_buffer, size(original_buffer))
        original_eltype = ka_storage_eltype(ctx, eltype(original))
        buffer_eltype = ka_storage_eltype(ctx, eltype(original_buffer))
        if original_eltype == buffer_eltype
            return reshape(buffer, size(original))
        else
            return reinterpret(reshape, original_eltype, buffer)
        end
    end

    r_buffer = Adapt.adapt(ctx, lsys.r_buffer)
    dx_buffer = Adapt.adapt(ctx, lsys.dx_buffer)
    r = backend_vector_alias(lsys.r, lsys.r_buffer, r_buffer)
    dx = backend_vector_alias(lsys.dx, lsys.dx_buffer, dx_buffer)

    nsystems = size(lsys.subsystems)
    subsystems = Matrix{LinearizedType}(undef, nsystems)
    r_offset = dx_offset = 0
    for col in axes(lsys.subsystems, 2), row in axes(lsys.subsystems, 1)
        old = lsys.subsystems[row, col]
        if row == col
            nr = length(old.r_buffer)
            ndx = length(old.dx_buffer)
            r_range = (r_offset + 1):(r_offset + nr)
            dx_range = (dx_offset + 1):(dx_offset + ndx)
            r_i_buffer = reshape(view(vec(r_buffer), r_range), size(old.r_buffer))
            dx_i_buffer = reshape(view(vec(dx_buffer), dx_range), size(old.dx_buffer))
            r_i = backend_vector_alias(old.r, old.r_buffer, r_i_buffer)
            dx_i = backend_vector_alias(old.dx, old.dx_buffer, dx_i_buffer)
            jac, jac_buffer = adapt_linearized_jacobian(ctx, old)
            subsystems[row, col] = LinearizedSystem(
                jac, r_i, dx_i, jac_buffer, r_i_buffer, dx_i_buffer,
                old.matrix_layout
            )
            r_offset += nr
            dx_offset += ndx
        else
            subsystems[row, col] = Adapt.adapt(ctx, old)
        end
    end
    @assert r_offset == length(r_buffer)
    @assert dx_offset == length(dx_buffer)
    schur_buffer = adapt_backend_value(ctx, lsys.schur_buffer)
    return MultiLinearizedSystem{typeof(lsys.matrix_layout)}(
        subsystems, r, dx, r_buffer, dx_buffer, lsys.reduction,
        FactorStore(), lsys.matrix_layout, schur_buffer
    )
end

adapt_backend_value(ctx, x::NamedTuple) = map(v -> adapt_backend_value(ctx, v), x)
adapt_backend_value(ctx, x::Tuple) = map(v -> adapt_backend_value(ctx, v), x)
function adapt_backend_value(ctx, x::AbstractDict)
    return (; (Symbol(k) => adapt_backend_value(ctx, v) for (k, v) in pairs(x))...)
end
adapt_backend_value(ctx, x::AbstractJutulStorage) =
    ImmutableJutulStorage(adapt_backend_value(ctx, data(x)))
adapt_backend_value(ctx, x::AbstractVector{<:AbstractJutulStorage}) =
    tuple((adapt_backend_value(ctx, v) for v in x)...)
adapt_backend_value(ctx, x) = Adapt.adapt(ctx, x)

# Forces are created together with the CPU simulator. Move only force values
# through this recursive interface: schedule and model containers stay on the
# host, while arrays of actual force objects are transferred in one operation.
struct BackendForces{H, D}
    host::H
    device::D
end

forces_for_host(forces::BackendForces) = forces.host
forces_for_backend(forces::BackendForces) = forces.device

function preprocess_forces(sim, ctx::KernelAbstractionsContext, forces)
    device_forces = transfer_forces_to_backend(ctx, forces)
    storage = get_simulator_storage(sim)
    if get_simulator_model(sim) isa MultiModel && haskey(storage, :host_evaluation)
        return BackendForces(forces, device_forces)
    else
        return device_forces
    end
end

function forces_for_timestep(
        sim, forces::BackendForces, timesteps,
        step_index; per_step = false
    )
    return forces
end

Base.getindex(forces::BackendForces, key) = forces.device[key]
function Base.getproperty(forces::BackendForces, name::Symbol)
    if name === :host || name === :device
        return getfield(forces, name)
    else
        return getproperty(getfield(forces, :device), name)
    end
end
Base.keys(forces::BackendForces) = keys(forces.device)
Base.values(forces::BackendForces) = values(forces.device)
Base.pairs(forces::BackendForces) = pairs(forces.device)
Base.haskey(forces::BackendForces, key) = haskey(forces.device, key)
Base.length(forces::BackendForces) = length(forces.device)
Base.iterate(forces::BackendForces, state...) = iterate(forces.device, state...)

transfer_forces_to_backend(ctx::KernelAbstractionsContext, ::Nothing) = nothing
transfer_forces_to_backend(ctx::KernelAbstractionsContext, force::JutulForce) =
    Adapt.adapt(ctx, force)
transfer_forces_to_backend(
    ctx::KernelAbstractionsContext,
    forces::AbstractVector{<:JutulForce}
) = Adapt.adapt(ctx, forces)
transfer_forces_to_backend(ctx::KernelAbstractionsContext, forces::NamedTuple) =
    map(force -> transfer_forces_to_backend(ctx, force), forces)
transfer_forces_to_backend(ctx::KernelAbstractionsContext, forces::Tuple) =
    map(force -> transfer_forces_to_backend(ctx, force), forces)
function transfer_forces_to_backend(
        ctx::KernelAbstractionsContext,
        forces::AbstractDict
    )
    out = copy(forces)
    for (key, force) in pairs(forces)
        out[key] = transfer_forces_to_backend(ctx, force)
    end
    return out
end
transfer_forces_to_backend(::KernelAbstractionsContext, force) = force

function Adapt.adapt_structure(ctx::KernelAbstractionsContext, model::SimulationModel)
    primary = adapt_backend_value(ctx, model.primary_variables)
    secondary = adapt_backend_value(ctx, model.secondary_variables)
    parameters = adapt_backend_value(ctx, model.parameters)
    equations = adapt_backend_value(ctx, model.equations)
    return SimulationModel(
        Adapt.adapt(ctx, model.domain),
        Adapt.adapt(ctx, model.system),
        ctx,
        Adapt.adapt(ctx, model.formulation),
        missing,
        primary,
        secondary,
        parameters,
        equations,
        Tuple(model.output_variables),
        nothing,
        model.optimization_level
    )
end

function Adapt.adapt_structure(to, model::KASimulationModel)
    # Property and equation definitions are passed to their kernels directly.
    # Keep the model argument lean so unrelated metadata with abstract/Union
    # fields cannot make an otherwise compatible kernel argument non-isbits.
    return SimulationModel(
        Adapt.adapt(to, model.domain),
        Adapt.adapt(to, model.system),
        Adapt.adapt(to, model.context),
        Adapt.adapt(to, model.formulation),
        missing,
        NamedTuple(),
        NamedTuple(),
        NamedTuple(),
        NamedTuple(),
        (),
        nothing,
        model.optimization_level
    )
end

function Adapt.adapt_structure(ctx::KernelAbstractionsContext, ctp::CrossTermPair)
    return CrossTermPair(
        ctp.target, ctp.source, ctp.target_equation, ctp.source_equation,
        Adapt.adapt(ctx, ctp.cross_term)
    )
end

function cpu_csr_model(model::SimulationModel)
    source = model.context
    context = ParallelCSRContext(
        1;
        matrix_layout = matrix_layout(source), thread_type = :serial
    )
    return SimulationModel(
        model.domain, model.system, context, model.formulation,
        model.data_domain, model.primary_variables, model.secondary_variables,
        model.parameters, model.equations, model.output_variables, model.extra,
        model.optimization_level
    )
end

function cpu_csr_model(model::MultiModel)
    models = (;
        (
            key => cpu_csr_model(submodel)
                for (key, submodel) in pairs(model.models)
        )...,
    )
    outer = ParallelCSRContext(
        1;
        matrix_layout = matrix_layout(model.context), thread_type = :serial
    )
    if isnothing(model.groups)
        groups = nothing
    else
        groups = copy(model.groups)
    end
    return MultiModel(
        models, multimodel_label(model);
        cross_terms = model.cross_terms,
        groups = groups,
        group_execution = model.group_execution,
        context = outer,
        reduction = model.reduction,
        specialize = false,
        specialize_ad = model.specialize_ad
    )
end

function Adapt.adapt_structure(ctx::KernelAbstractionsContext, model::MultiModel)
    function backend_subcontext(key, submodel)
        source = submodel.context
        reduce_memory = ctx.reduce_memory &&
            group_execution_mode(model, key) == SolveFullyOnDevice
        return KernelAbstractionsContext(
            ctx.backend;
            float_type = float_type(ctx),
            index_type = index_type(ctx),
            linear_float_type = linear_float_type(ctx),
            linear_index_type = linear_index_type(ctx),
            matrix_layout = matrix_layout(source),
            workgroupsize = workgroupsize(ctx, nothing),
            minbatch = minbatch(ctx),
            use_kernels_for_secondary = ctx.use_kernels_for_secondary,
            secondary_scheme = context_secondary_scheme(ctx),
            reduce_memory = reduce_memory,
            use_vendor_linalg = ctx.use_vendor_linalg
        )
    end
    models = (;
        (
            key => Adapt.adapt(backend_subcontext(key, submodel), submodel)
                for (key, submodel) in pairs(model.models)
        )...,
    )
    cross_terms = [Adapt.adapt(ctx, ct) for ct in model.cross_terms]
    if isnothing(model.groups)
        groups = nothing
    else
        groups = copy(model.groups)
    end
    label = multimodel_label(model)
    return MultiModel(
        models, label;
        cross_terms = cross_terms,
        groups = groups,
        group_execution = model.group_execution,
        context = ctx,
        reduction = model.reduction,
        specialize = false,
        specialize_ad = model.specialize_ad
    )
end

struct HostCrossTermEvaluation
    host::Vector{Int}
    mixed::Vector{Int}
    mixed_models::Vector{Symbol}
    mixed_on_host::Bool
end

struct HostEvaluationStorage{M, S, K}
    model::M
    storage::S
    keys::K
    cross_term_evaluation::HostCrossTermEvaluation
end

function host_substorage_mirror(storage, model)
    # A submodel's equation and primary-variable views point into the outer
    # multimodel linear system. Rebuild them against local buffers so retaining
    # a small host-evaluated submodel does not also retain the fully device-side
    # models' CPU residual and increment buffers through a parent view.
    mirror = JutulStorage(OrderedDict{Symbol, Any}(pairs(data(storage))))
    views = storage.views
    if ismissing(views.equations)
        residual = missing
    else
        residual = zeros(
            float_type(model.context), number_of_equations(model)
        )
    end
    if ismissing(views.primary_variables)
        increment = missing
    else
        increment = zeros(
            float_type(model.context), number_of_degrees_of_freedom(model)
        )
    end
    mirror[:views] = setup_equations_and_primary_variable_views(
        mirror, model, residual, increment
    )
    return mirror
end

function setup_host_evaluation(
        model_cpu, storage_cpu, model_backend,
        storage_backend, host_keys;
        mixed_cross_terms_on_host::Bool = true
    )
    function is_host_key(key)
        return key in host_keys
    end

    host_cross_terms = Int[]
    mixed_cross_terms = Int[]
    mixed_models = Symbol[]
    mixed_device_models = Symbol[]
    for index in eachindex(model_backend.cross_terms)
        ctp = model_backend.cross_terms[index]
        target_on_host = is_host_key(ctp.target)
        source_on_host = is_host_key(ctp.source)
        if target_on_host && source_on_host
            push!(host_cross_terms, index)
        elseif target_on_host || source_on_host
            push!(mixed_cross_terms, index)
            if mixed_cross_terms_on_host
                push!(host_cross_terms, index)
                mixed_model = target_on_host ? ctp.source : ctp.target
                if !(mixed_model in mixed_device_models)
                    push!(mixed_device_models, mixed_model)
                end
            else
                mixed_model = target_on_host ? ctp.target : ctp.source
            end
            if !(mixed_model in mixed_models)
                push!(mixed_models, mixed_model)
            end
        end
    end

    models = OrderedDict{Symbol, Any}()
    storages = OrderedDict{Symbol, Any}()
    states = JutulStorage()
    states0 = JutulStorage()
    for key in submodels_symbols(model_backend)
        if is_host_key(key)
            submodel = model_cpu[key]
            substorage = host_substorage_mirror(storage_cpu[key], submodel)
        elseif key in mixed_device_models
            submodel = model_cpu[key]
            # Retain the original CPU storage as the cross-term mirror. Its
            # static state0/parameter data remains valid; only current state is
            # refreshed from the backend in the nonlinear loop.
            substorage = storage_cpu[key]
        else
            # Fully device-side entries are shared with the backend simulator.
            # In particular, there is no retained CPU state for these models.
            submodel = model_backend[key]
            substorage = storage_backend[key]
        end
        models[key] = submodel
        storages[key] = substorage
        states[key] = substorage.state
        states0[key] = substorage.state0
    end

    cross_terms = Vector{CrossTermPair}()
    cross_term_storage = Any[]
    for index in eachindex(model_backend.cross_terms)
        ctp = model_backend.cross_terms[index]
        target_on_host = is_host_key(ctp.target)
        source_on_host = is_host_key(ctp.source)
        evaluate_on_host = target_on_host && source_on_host
        evaluate_on_host |= mixed_cross_terms_on_host &&
            (target_on_host || source_on_host)
        if evaluate_on_host
            push!(cross_terms, model_cpu.cross_terms[index])
            push!(cross_term_storage, storage_cpu.cross_terms[index])
        else
            push!(cross_terms, ctp)
            push!(cross_term_storage, storage_backend.cross_terms[index])
        end
    end
    cross_term_evaluation = HostCrossTermEvaluation(
        host_cross_terms, mixed_cross_terms, mixed_models,
        mixed_cross_terms_on_host
    )

    if isnothing(model_backend.groups)
        groups = nothing
    else
        groups = copy(model_backend.groups)
    end
    evaluation_model = MultiModel(
        models, multimodel_label(model_backend);
        cross_terms = cross_terms,
        groups = groups,
        group_execution = model_backend.group_execution,
        context = model_cpu.context,
        reduction = model_backend.reduction,
        specialize = false,
        specialize_ad = model_backend.specialize_ad
    )

    # Start with backend-owned outer storage and replace only the pieces that
    # are deliberately evaluated on the host. This gives multimodel hooks a
    # complete view without retaining the original CPU multimodel storage.
    evaluation_data = OrderedDict{Symbol, Any}(pairs(data(storage_backend)))
    for (key, substorage) in storages
        evaluation_data[key] = substorage
    end
    evaluation_data[:state] = states
    evaluation_data[:state0] = states0
    evaluation_data[:cross_terms] = cross_term_storage
    evaluation_storage = JutulStorage(evaluation_data)
    setup_multimodel_maps!(evaluation_storage, evaluation_model)
    return HostEvaluationStorage(
        evaluation_model, evaluation_storage,
        host_keys, cross_term_evaluation
    )
end

function prepare_host_transfer!(
        backend::KernelAbstractions.Backend,
        value::Array
    )
    KernelAbstractions.pagelock!(backend, value)
    return value
end

function host_transfer_root_array(value)
    while value isa Union{
            SubArray,
            Base.ReshapedArray,
            Base.ReinterpretArray,
            LinearAlgebra.Adjoint,
            LinearAlgebra.Transpose,
        }
        value = parent(value)
    end
    return value
end

function prepare_host_transfer_value!(backend, value, seen::IdDict)
    Base.@nospecialize value
    if value isa AbstractArray
        root = host_transfer_root_array(value)
        if root isa Array && !isempty(root) && !haskey(seen, root)
            seen[root] = nothing
            prepare_host_transfer!(backend, root)
        end
    elseif value isa AbstractJutulStorage || value isa NamedTuple ||
            value isa Tuple
        for entry in values(value)
            prepare_host_transfer_value!(backend, entry, seen)
        end
    elseif value isa GenericAutoDiffCache || value isa CompactAutoDiffCache
        prepare_host_transfer_value!(backend, value.entries, seen)
    elseif value isa ConservationLawTPFAStorage
        prepare_host_transfer_value!(backend, value.accumulation, seen)
        if !ismissing(value.half_face_flux_cells)
            prepare_host_transfer_value!(
                backend, value.half_face_flux_cells, seen
            )
        end
        if !ismissing(value.half_face_flux_faces)
            prepare_host_transfer_value!(
                backend, value.half_face_flux_faces, seen
            )
        end
        if !isnothing(value.sources)
            prepare_host_transfer_value!(backend, value.sources, seen)
        end
    end
    return value
end

function prepare_host_evaluation_transfer!(backend, host::HostEvaluationStorage)
    seen = IdDict{Any, Nothing}()
    for key in host.keys
        host_storage = host.storage[key]
        prepare_host_transfer_value!(backend, host_storage.equations, seen)
        prepare_host_transfer_value!(
            backend, host_storage.views.primary_variables, seen
        )
        prepare_host_transfer_value!(
            backend, host_storage.views.equations, seen
        )
    end
    for key in host.cross_term_evaluation.mixed_models
        host_storage = host.storage[key]
        for state_key in keys(host_storage.state)
            if !haskey(host_storage.parameters, state_key)
                prepare_host_transfer_value!(
                    backend, host_storage.state[state_key], seen
                )
            end
        end
    end
    for index in host.cross_term_evaluation.host
        cross_term = host.storage.cross_terms[index]
        prepare_host_transfer_value!(backend, cross_term.target, seen)
        prepare_host_transfer_value!(backend, cross_term.source, seen)
    end
    return host
end

function backend_copyto!(destination::AbstractArray, source::AbstractArray)
    if length(destination) != length(source)
        throw(
            DimensionMismatch(
                "backend copy requires equal lengths, got $(length(destination)) and $(length(source))"
            )
        )
    end
    if destination === source
        return destination
    end
    if isempty(destination)
        return destination
    end
    backend = KernelAbstractions.get_backend(destination)
    source_backend = KernelAbstractions.get_backend(source)
    backend_is_cpu = backend isa KernelAbstractions.CPU
    source_backend_is_cpu = source_backend isa KernelAbstractions.CPU
    same_eltype = eltype(destination) == eltype(source)
    if backend_is_cpu && !source_backend_is_cpu
        has_native_transfer = applicable(KernelAbstractions.copyto!, source_backend, destination, source)
        if same_eltype && has_native_transfer
            # Repeated host mirrors are pinned during backend transfer. Queue
            # the device-to-host copy directly into that storage instead of
            # allocating a temporary host array for every state field.
            KernelAbstractions.copyto!(source_backend, destination, source)
        else
            # Avoid scalar iteration for backends without a direct copy hook.
            copyto!(destination, Adapt.adapt(Array, source))
        end
    elseif !backend_is_cpu && source_backend_is_cpu && !same_eltype
        converted = convert.(eltype(destination), source)
        KernelAbstractions.copyto!(backend, destination, converted)
        # The backend copy may be queued asynchronously. Keep the temporary
        # conversion buffer alive until that copy has completed.
        KernelAbstractions.synchronize(backend)
    elseif applicable(KernelAbstractions.copyto!, backend, destination, source)
        # Host-evaluated submodels own their source buffers for the duration of
        # the simulation. Queue their copies on the backend so a structured
        # state transfer requires one synchronization instead of one per field.
        KernelAbstractions.copyto!(backend, destination, source)
    else
        copyto!(destination, source)
    end
    return destination
end

# Equation-major views are represented as adjoints of reshaped slices. Peel
# identical structural wrappers before copying so CPU/backend transfers use a
# contiguous bulk copy instead of LinearAlgebra's scalar transpose routine.
function backend_copyto!(
        destination::LinearAlgebra.Adjoint,
        source::LinearAlgebra.Adjoint
    )
    backend_copyto!(parent(destination), parent(source))
    return destination
end

function backend_copyto!(
        destination::LinearAlgebra.Transpose,
        source::LinearAlgebra.Transpose
    )
    backend_copyto!(parent(destination), parent(source))
    return destination
end

function backend_copyto!(
        destination::Base.ReshapedArray,
        source::AbstractArray
    )
    backend_copyto!(parent(destination), vec(source))
    return destination
end

function backend_copyto!(
        destination::SubArray{T, 1, P, I, true},
        source::AbstractArray
    ) where {T, P, I}
    indices = parentindices(destination)
    if length(indices) == 1 && only(indices) isa AbstractUnitRange
        range = only(indices)
        linear_source = vec(source)
        copyto!(
            parent(destination), first(range), linear_source,
            firstindex(linear_source), length(destination)
        )
    else
        copyto!(destination, source)
    end
    return destination
end

function backend_copyto!(
        destination::AbstractJutulStorage,
        source::AbstractJutulStorage
    )
    for key in keys(destination)
        if !haskey(source, key)
            continue
        end
        backend_copyto!(destination[key], source[key])
    end
    return destination
end

function backend_copyto!(destination::NamedTuple, source)
    for key in keys(destination)
        if !haskey(source, key)
            continue
        end
        backend_copyto!(destination[key], source[key])
    end
    return destination
end

function backend_copyto!(destination::GenericAutoDiffCache, source::GenericAutoDiffCache)
    backend_copyto!(destination.entries, source.entries)
    return destination
end

function backend_copyto!(destination::CompactAutoDiffCache, source::CompactAutoDiffCache)
    backend_copyto!(destination.entries, source.entries)
    return destination
end

function backend_copyto!(
        destination::ConservationLawTPFAStorage,
        source::ConservationLawTPFAStorage
    )
    backend_copyto!(destination.accumulation, source.accumulation)
    if !ismissing(destination.half_face_flux_cells)
        backend_copyto!(
            destination.half_face_flux_cells,
            source.half_face_flux_cells
        )
    end
    if !ismissing(destination.half_face_flux_faces)
        backend_copyto!(
            destination.half_face_flux_faces,
            source.half_face_flux_faces
        )
    end
    if !isnothing(destination.sources) && !isnothing(source.sources)
        backend_copyto!(destination.sources, source.sources)
    end
    return destination
end

function adapt_simulation_storage(
        ctx::KernelAbstractionsContext, storage_cpu,
        model, lsys = nothing
    )
    function adapt_variable_definitions(definitions)
        adapted = adapt_backend_value(ctx, definitions)
        return JutulStorage(data(adapted))
    end

    function state_references(state, definitions)
        return (; (key => state[key] for key in keys(definitions))...)
    end

    state = adapt_backend_value(ctx, storage_cpu.state)
    state0 = adapt_backend_value(ctx, storage_cpu.state0)
    equations = adapt_backend_value(ctx, storage_cpu.equations)
    variable_definitions = adapt_variable_definitions(
        storage_cpu.variable_definitions
    )

    converted = OrderedDict{Symbol, Any}()
    for (key, value) in pairs(data(storage_cpu))
        if key in (
                :state, :state0, :LinearizedSystem, :equations,
                :variable_definitions, :primary_variables, :parameters, :views,
            )
            continue
        end
        converted[key] = adapt_backend_value(ctx, value)
    end
    converted[:state] = state
    converted[:state0] = state0
    state_evaluation = maybe_convert_evaluation_state(state, ctx)
    if !isnothing(state_evaluation)
        state0_evaluation = maybe_convert_evaluation_state(state0, ctx)
        if isnothing(state0_evaluation)
            error("Evaluation-state conversion must be defined for both state and state0")
        end
        converted[:evaluation_state] = state_evaluation
        converted[:evaluation_state0] = state0_evaluation
    end
    converted[:equations] = equations
    converted[:variable_definitions] = variable_definitions
    converted[:primary_variables] = state_references(
        state, variable_definitions.primary_variables
    )
    converted[:parameters] = state_references(
        state, variable_definitions.parameters
    )
    if !isnothing(lsys)
        converted[:LinearizedSystem] = lsys
    end
    return JutulStorage(converted)
end

"""
    transfer_to_backend(simulator, backend; do_copy=true, kwarg...)
    transfer_to_backend(simulator, context::KernelAbstractionsContext; do_copy=true)

Adapt a fully initialized CPU simulator to a KernelAbstractions backend.
[`SimulationModel`](@ref) and [`MultiModel`](@ref) are supported. Sparsity
discovery and Jacobian/cross-term alignment finish on the CPU before the CSR
arrays are moved. Array aliases used by primary variables, parameters, residual
views and Jacobian buffers are rebuilt against the adapted root arrays.

With `do_copy=true` (default), copy buffers as needed to keep the original
simulator valid. Set `do_copy=false` to reuse its buffers, including modifying
CSR alignment in place. The original simulator is then modified and cannot be
assumed to work. Copies required for independent host/backend evaluation mirrors
are still made.

Submodels marked `AssembleOnDevice` retain their CPU model and storage and copy
into preallocated backend mirrors after evaluation. Mixed host/device cross
terms execute on the host by default; set `mixed_cross_terms_on_host=false` to
use backend evaluation instead.
"""
function transfer_to_backend(
        sim::Simulator, backend;
        do_copy::Bool = true,
        group_execution = missing,
        mixed_cross_terms_on_host::Bool = true,
        kwarg...
    )
    model = sim.model
    if !(model isa Union{SimulationModel, MultiModel})
        throw(
            ArgumentError(
                "KernelAbstractions transfer supports SimulationModel and MultiModel simulators"
            )
        )
    end
    ctx = KernelAbstractionsContext(
        backend;
        float_type = float_type(model.context),
        index_type = index_type(model.context),
        matrix_layout = matrix_layout(model.context),
        kwarg...
    )
    return transfer_to_backend(
        sim, ctx;
        do_copy = do_copy,
        group_execution = group_execution,
        mixed_cross_terms_on_host = mixed_cross_terms_on_host
    )
end

Base.@noinline function transfer_to_backend(
        sim::Simulator,
        ctx::KernelAbstractionsContext;
        do_copy::Bool = true,
        group_execution = missing,
        mixed_cross_terms_on_host::Bool = true
    )
    Base.@nospecialize sim
    return with_gpu_transfer_cache() do
        transfer_simulator_to_backend(sim, ctx, do_copy, group_execution, mixed_cross_terms_on_host)
    end
end

function transfer_simulator_to_backend(sim, ctx, do_copy, group_execution, mixed_cross_terms_on_host)
    Base.@nospecialize sim
    if !ismissing(group_execution)
        sim = set_transfer_group_execution(sim, group_execution)
    end
    model_cpu = sim.model
    if !(model_cpu isa SimulationModel)
        return transfer_multimodel_to_backend(
            sim, ctx;
            do_copy = do_copy,
            mixed_cross_terms_on_host = mixed_cross_terms_on_host
        )
    end
    storage_cpu = sim.storage
    if do_copy && is_cpu_backend(ctx)
        storage_cpu = deepcopy(storage_cpu)
    end
    model = Adapt.adapt(ctx, model_cpu)

    lsys = Adapt.adapt(linear_solver_context(ctx), storage_cpu.LinearizedSystem)
    storage = adapt_simulation_storage(ctx, storage_cpu, model, lsys)
    data(storage)[:views] = setup_equations_and_primary_variable_views(
        storage, model, lsys.r_buffer, lsys.dx_buffer
    )
    storage = convert_to_immutable_storage(storage)
    synchronize(ctx)
    return Simulator(sim.executor, model, storage)
end

Base.@noinline function set_transfer_group_execution(sim::Simulator, policy)
    Base.@nospecialize sim policy
    function execution_for_submodel(key, submodel)
        if policy isa Function
            mode = policy(key, submodel)
        elseif policy isa AbstractDict || policy isa NamedTuple
            mode = get(
                policy, key,
                get(policy, :default, SolveFullyOnDevice)
            )
        else
            throw(
                ArgumentError(
                    "group_execution must be a function or keyed collection"
                )
            )
        end
        if !(mode isa DeviceExecutionMode)
            throw(
                ArgumentError(
                    "Execution policy for $key must be a DeviceExecutionMode, " *
                        "got $(typeof(mode))"
                )
            )
        end
        return mode
    end

    model = sim.model
    if !(model isa MultiModel)
        throw(
            ArgumentError(
                "Per-model execution policies require a MultiModel simulator"
            )
        )
    end
    keys_m = collect(submodels_symbols(model))
    modes_by_key = map(keys_m) do key
        execution_for_submodel(key, model[key])
    end
    if isnothing(model.groups)
        groups = nothing
    else
        groups = copy(model.groups)
    end
    rebuilt = MultiModel(
        model.models, multimodel_label(model);
        cross_terms = model.cross_terms,
        groups = groups,
        group_execution = modes_by_key,
        context = model.context,
        reduction = model.reduction,
        specialize = false,
        specialize_ad = model.specialize_ad
    )
    return Simulator(sim.executor, rebuilt, sim.storage)
end

function transfer_multimodel_to_backend(
        sim::Simulator,
        ctx::KernelAbstractionsContext;
        do_copy::Bool = true,
        mixed_cross_terms_on_host::Bool = true
    )
    model_cpu = sim.model
    if !(model_cpu isa MultiModel)
        throw(
            ArgumentError(
                "KernelAbstractions transfer supports SimulationModel and MultiModel simulators"
            )
        )
    end
    storage_cpu = sim.storage

    modes = model_cpu.group_execution
    if all(==(NothingOnDevice), modes)
        return sim
    end
    if any(==(NothingOnDevice), modes)
        throw(
            ArgumentError(
                "Backend transfer cannot combine all-NothingOnDevice groups with device-resident groups"
            )
        )
    end
    storage_cpu = prepare_backend_transfer!(storage_cpu, model_cpu)
    host_keys = tuple(
        (
            key for key in submodels_symbols(model_cpu)
                if group_execution_mode(model_cpu, key) == AssembleOnDevice
        )...
    )
    for key in host_keys
        prepare_backend_transfer!(storage_cpu[key], model_cpu[key])
    end

    # Multimodel applications often use CSC for their tiny well/facility
    # groups even when the reservoir already uses CSR. Rebuild only the
    # sparsity/alignment copy on the CPU so every backend block has static CSR
    # ordering before any arrays are transferred.
    model_setup = cpu_csr_model(model_cpu)
    setup_data = OrderedDict{Symbol, Any}(pairs(data(storage_cpu)))
    # CPU adaptation reuses arrays, so retained host evaluation mirrors still
    # need separate buffers even when the original simulator is discarded.
    if do_copy || (is_cpu_backend(ctx) && !isempty(host_keys))
        # Only equation/cross-term caches are changed by CSR alignment. Share
        # the remaining CPU storage until adaptation.
        setup_data[:cross_terms] = deepcopy(storage_cpu.cross_terms)
        for key in submodels_symbols(model_cpu)
            substorage = storage_cpu[key]
            subdata = OrderedDict{Symbol, Any}(pairs(data(substorage)))
            subdata[:equations] = deepcopy(substorage.equations)
            if is_cpu_backend(ctx)
                subdata[:state], subdata[:state0] = deepcopy((substorage.state, substorage.state0))
            end
            setup_data[key] = JutulStorage(subdata)
        end
    end
    storage_setup = JutulStorage(setup_data)
    setup_linearized_system!(storage_setup, model_setup)
    align_equations_to_linearized_system!(storage_setup, model_setup)
    align_cross_terms_to_linearized_system!(storage_setup, model_setup)

    model = Adapt.adapt(ctx, model_setup)
    linear_ctx = linear_solver_context(ctx)
    lsys = Adapt.adapt(linear_ctx, storage_setup.LinearizedSystem)
    converted = OrderedDict{Symbol, Any}()

    ignored = (
        :state, :state0, :LinearizedSystem, :cross_terms,
        :cross_term_targets_no_symmetry, :cross_term_targets_with_symmetry,
        :multi_model_maps, :eq_maps,
    )
    model_keys = submodels_symbols(model_cpu)
    for (key, value) in pairs(data(storage_setup))
        if key in model_keys || key in ignored
            continue
        end
        converted[key] = adapt_backend_value(ctx, value)
    end
    converted[:jacobian_reset_positions] = setup_jacobian_reset_positions(
        storage_setup, model_setup, linear_ctx
    )

    state = JutulStorage()
    state0 = JutulStorage()
    for key in model_keys
        submodel = model[key]
        subcontext = submodel.context
        substorage = adapt_simulation_storage(
            subcontext, storage_setup[key], submodel
        )
        converted[key] = substorage
        state[key] = substorage.state
        state0[key] = substorage.state0
    end
    converted[:state] = state
    converted[:state0] = state0
    converted[:LinearizedSystem] = lsys
    cross_term_storage = [
        adapt_backend_value(ctx, ct_s)
            for ct_s in storage_setup.cross_terms
    ]
    cross_term_storage = map(eachindex(model.cross_terms)) do index
        pair = model.cross_terms[index]
        target = pair.target
        source = pair.source
        target_on_host = target in host_keys
        source_on_host = source in host_keys
        evaluate_on_host = target_on_host && source_on_host
        evaluate_on_host |= mixed_cross_terms_on_host &&
            (target_on_host || source_on_host)
        if evaluate_on_host
            cross_term_storage[index]
        else
            model_t = model[target]
            model_s = model[source]
            equation = ct_equation(model_t, pair.target_equation)
            plan = setup_cross_term_evaluation(
                cross_term_storage[index], pair.cross_term, equation,
                converted[target], converted[source], model_t, model_s
            )
            evaluation = maybe_convert_cross_term_evaluation(plan, ctx)
            if isnothing(evaluation)
                cross_term_storage[index]
            else
                PreparedCrossTermStorage(
                    cross_term_storage[index], evaluation
                )
            end
        end
    end
    converted[:cross_terms] = cross_term_storage
    storage = JutulStorage(converted)
    setup_multimodel_maps!(storage, model)
    setup_equations_and_primary_variable_views!(storage, model, lsys)
    # Keep the outer multimodel storage dynamic: specializing it would encode
    # every submodel name and every well/cross-term storage type in one giant
    # compiler type. Individual submodel fields remain immutable and concrete
    # when dispatched to their kernels.
    storage = specialize_simulator_storage(storage, model, false)
    if !isempty(host_keys)
        host_evaluation = setup_host_evaluation(
            model_cpu, storage_cpu, model, storage, host_keys;
            mixed_cross_terms_on_host = mixed_cross_terms_on_host
        )
        prepare_host_evaluation_transfer!(ctx.backend, host_evaluation)
        data(storage)[:host_evaluation] = host_evaluation
    end
    synchronize(ctx)
    return Simulator(sim.executor, model, storage)
end

function setup_jacobian_reset_positions(storage, model, context)
    lsys = storage.LinearizedSystem
    model_keys = collect(submodels_symbols(model))
    if lsys isa LinearizedSystem
        return jacobian_reset_positions(storage, model, model_keys, lsys, context)
    end
    positions = map(axes(lsys.subsystems, 1)) do group
        group_keys = model_keys[model.groups .== group]
        jacobian_reset_positions(storage, model, group_keys, lsys[group, group], context)
    end
    return all(isnothing, positions) ? nothing : positions
end

function jacobian_reset_positions(storage, model, model_keys, lsys, context)
    blocks = nonzeros(lsys.jac)
    eltype(blocks) <: StaticArrays.StaticMatrix || return nothing
    block_shape = size(eltype(blocks))
    needs_reset = trues(length(blocks))
    for key in model_keys
        for (name, equation) in pairs(model[key].equations)
            eq_storage = storage[key].equations[name]
            if !(equation isa ConservationLaw{<:Any, <:TwoPointPotentialFlowHardCoded}) ||
                    !(eq_storage isa ConservationLawTPFAStorage) ||
                    !(eq_storage.half_face_flux_cells isa CompactAutoDiffCache) ||
                    !isnothing(eq_storage.half_face_flux_faces)
                return nothing
            end
            # The accumulation and cell flux assembly assign entire blocks.
            # Cross terms are added afterwards, so clear any unassigned blocks.
            accumulation = eq_storage.accumulation.jacobian_positions
            flux = eq_storage.half_face_flux_cells.jacobian_positions
            mark_assigned_jacobian_blocks!(needs_reset, accumulation, block_shape) || return nothing
            mark_assigned_jacobian_blocks!(needs_reset, flux, block_shape) || return nothing
        end
    end
    all(needs_reset) && return nothing
    return Adapt.adapt(context, findall(needs_reset))
end

mark_assigned_jacobian_blocks!(needs_reset, positions, block_shape) = false

function mark_assigned_jacobian_blocks!(
        needs_reset, positions::Jutul.BlockJacobianPositions{I, Ne, Np}, block_shape
    ) where {I, Ne, Np}
    (Ne, Np) == block_shape || return false
    for position in positions.first_positions
        if position > 0
            block, offset = divrem(position - 1, Ne * Np)
            if iszero(offset)
                needs_reset[block + 1] = false
            end
        end
    end
    return true
end

function transfer_adjoint_simulator(simulator, execution_model::KASimulationModel)
    layout = matrix_layout(simulator.model.context)
    context = with_matrix_layout(execution_model.context, layout)
    return transfer_to_backend(simulator, context)
end

# Parameter Jacobians are rectangular and use scalar equation-major CSR.
adjoint_parameter_context(::KASimulationModel) = ParallelCSRContext()
function adjoint_parameter_context(model::MultiModel)
    if model.context isa KernelAbstractionsContext
        return ParallelCSRContext()
    end
    return DefaultContext()
end

function transfer_adjoint_simulator(
        simulator, execution_model::MultiModel, mixed_cross_terms_on_host = true
    )
    context = execution_model.context
    if !(context isa KernelAbstractionsContext)
        return simulator
    end
    policy = Dict{Symbol, DeviceExecutionMode}()
    for key in submodels_symbols(execution_model)
        policy[key] = group_execution_mode(execution_model, key)
    end
    layout = matrix_layout(simulator.model.context)
    context = with_matrix_layout(context, layout)
    return transfer_to_backend(
        simulator, context; group_execution = policy, mixed_cross_terms_on_host
    )
end

@kernel function adjoint_block_order_kernel!(
        destination, source, n, bz,
        to_canonical
    )
    index = @index(Global)
    if index <= n * bz
        block = (index - 1) ÷ n + 1
        entity = (index - 1) % n + 1
        block_major = (entity - 1) * bz + block
        if to_canonical
            @inbounds destination[index] = source[block_major]
        else
            @inbounds destination[block_major] = source[index]
        end
    end
end

function adjoint_transfer_canonical_order_inner!(
        destination::AbstractArray,
        source::AbstractArray, model::KASimulationModel, ::BlockMajorLayout,
        to_canonical
    )
    bz = 0
    for entity in get_primary_variable_ordered_entities(model)
        if bz != 0
            error("Assumed that block major has a single entity group")
        end
        bz = degrees_of_freedom_per_entity(model, entity)::Int
    end
    n = length(source) ÷ bz
    context = model.context
    kernel! = adjoint_block_order_kernel!(context.backend)
    event = kernel!(
        destination, source, n, bz, to_canonical;
        ndrange = length(source)
    )
    if !isnothing(event)
        wait(event)
    end
    return destination
end

@kernel function ka_csr_mul_kernel!(y, nzval, colval, rowptr, x, alpha, beta)
    row = @index(Global)
    value_row = zero(eltype(y))
    @inbounds for pos in rowptr[row]:(rowptr[row + 1] - 1)
        value_row += nzval[pos] * x[colval[pos]]
    end
    if iszero(beta)
        @inbounds y[row] = alpha * value_row
    else
        @inbounds y[row] = alpha * value_row + beta * y[row]
    end
end

function LinearAlgebra.mul!(
        y::AbstractVector,
        A::StaticSparsityMatrixCSR{Tv, Ti, V, I, R, B},
        x::AbstractVector, alpha::Number, beta::Number
    ) where {
        Tv, Ti <: Integer, V, I, R, B <: KernelAbstractions.Backend,
    }
    length(y) == size(A, 1) || throw(DimensionMismatch())
    length(x) == size(A, 2) || throw(DimensionMismatch())
    if A.use_vendor_linalg && KAPreconditioners.vendor_spmv!(
            KAPreconditioners.logical_backend_buffer(y), A,
            KAPreconditioners.logical_backend_buffer(x), alpha, beta
        )
        return y
    end
    scalar_type = KAPreconditioners.matrix_scalar_type(eltype(y))
    alpha = convert(scalar_type, alpha)
    beta = convert(scalar_type, beta)
    kernel! = ka_csr_mul_kernel!(A.backend)
    event = kernel!(y, A.nzval, A.colval, A.rowptr, x, alpha, beta; ndrange = size(A, 1))
    if !isnothing(event)
        wait(event)
    end
    return y
end

function LinearAlgebra.mul!(
        y::AbstractVector,
        A::StaticSparsityMatrixCSR{Tv, Ti, V, I, R, B},
        x::AbstractVector, alpha::Number, beta::Number
    ) where {
        Tv, Ti <: Integer, V <: Vector, I <: Vector, R <: Vector,
        B <: KernelAbstractions.CPU,
    }
    length(y) == size(A, 1) || throw(DimensionMismatch())
    length(x) == size(A, 2) || throw(DimensionMismatch())
    scalar_type = KAPreconditioners.matrix_scalar_type(eltype(y))
    alpha = convert(scalar_type, alpha)
    beta = convert(scalar_type, beta)
    KAPreconditioners.foreach_cpu_row(size(A, 1), A.minbatch) do row
        value_row = KAPreconditioners.csr_row_product(A, x, row, eltype(y))
        if iszero(beta)
            @inbounds y[row] = alpha * value_row
        else
            @inbounds y[row] = alpha * value_row + beta * y[row]
        end
    end
    return y
end

mutable struct HostBackendFactorization{F, V}
    factorization::F
    right_hand_side::V
    solution::V
end

function host_backend_factorization(matrix::StaticSparsityMatrixCSR)
    host_matrix = KAPreconditioners.sparse_matrix(matrix)
    factorization = lu(host_matrix)
    # UMFPACK promotes Float32 input to Float64. Its ldiv! requires work
    # vectors matching the factorization, so use the resulting scalar type
    # and convert only at the backend boundary.
    scalar_type = eltype(factorization)
    right_hand_side = Vector{scalar_type}(undef, size(host_matrix, 1))
    solution = similar(right_hand_side)
    return HostBackendFactorization(
        factorization, right_hand_side, solution
    )
end

function factorize_linear_system(
        constructor,
        matrix::StaticSparsityMatrixCSR{
            Tv, Ti, V, I, R, B,
        }
    ) where {
        Tv, Ti <: Integer, V, I, R, B <: KernelAbstractions.Backend,
    }
    return host_backend_factorization(matrix)
end

function factorize_linear_system(
        ::typeof(lu),
        matrix::StaticSparsityMatrixCSR{
            Tv, Ti, V, I, R, B,
        }
    ) where {
        Tv, Ti <: Integer, V, I, R, B <: KernelAbstractions.Backend,
    }
    if !applicable(KAPreconditioners.setup_preferred_sparse_lu, matrix)
        F = KASparseFactorizations.try_factorize(matrix)
        isnothing(F) || return F
    end
    return KAPreconditioners.setup_sparse_lu(matrix)
end

function refactorize_linear_system!(
        update!, factorization::KASparseFactorizations.BlockSparseLU,
        matrix::StaticSparsityMatrixCSR
    )
    return KASparseFactorizations.refactorize!(factorization, matrix)
end

function refactorize_linear_system!(
        update!, factorization::KAPreconditioners.SparseLU,
        matrix::StaticSparsityMatrixCSR
    )
    return KAPreconditioners.resetup_sparse_lu!(factorization, matrix)
end

function refactorize_linear_system!(
        update!,
        factorization::HostBackendFactorization,
        matrix::StaticSparsityMatrixCSR{
            Tv, Ti, V, I, R, B,
        }
    ) where {
        Tv, Ti <: Integer, V, I, R, B <: KernelAbstractions.Backend,
    }
    factorization.factorization = lu(KAPreconditioners.sparse_matrix(matrix))
    return factorization
end

function refactorize_linear_system!(
        update!,
        factorization::KAPreconditioners.DenseLUState,
        matrix::StaticSparsityMatrixCSR
    )
    return KAPreconditioners.update_coarse_solver!(factorization, matrix)
end

function transfer_csr_to_backend(
        reference::StaticSparsityMatrixCSR{
            Tv, Ti, V, I, R, B,
        },
        matrix::StaticSparsityMatrixCSR
    ) where {
        Tv, Ti <: Integer, V, I, R, B <: KernelAbstractions.Backend,
    }
    values = similar(reference.nzval, eltype(matrix.nzval), length(matrix.nzval))
    columns = similar(reference.colval, eltype(matrix.colval), length(matrix.colval))
    rows = similar(reference.rowptr, eltype(matrix.rowptr), length(matrix.rowptr))
    copyto!(values, matrix.nzval)
    copyto!(columns, matrix.colval)
    copyto!(rows, matrix.rowptr)
    return StaticSparsityMatrixCSR(
        values, columns, rows, size(matrix, 1), size(matrix, 2),
        reference.backend; nthreads = reference.nthreads,
        minbatch = reference.minbatch, thread_type = reference.thread_type,
        use_vendor_linalg = reference.use_vendor_linalg
    )
end

function LinearAlgebra.ldiv!(
        output::AbstractVector,
        factorization::HostBackendFactorization,
        right_hand_side::AbstractVector
    )
    copyto!(factorization.right_hand_side, right_hand_side)
    ldiv!(
        factorization.solution, factorization.factorization,
        factorization.right_hand_side
    )
    copyto!(output, factorization.solution)
    return output
end

function linear_solve!(
        sys::LinearizedSystem{L, J}, solver::LUSolver, arg...;
        dx = sys.dx_buffer, r = sys.r_buffer, kwarg...
    ) where {
        L, Tv <: AbstractFloat, Ti <: Integer, V, I, R,
        B <: KernelAbstractions.Backend,
        J <: StaticSparsityMatrixCSR{Tv, Ti, V, I, R, B},
    }
    if length(sys.dx_buffer) > solver.max_size
        error("System too big for LU solver. You can increase max_size at your own peril.")
    end
    # In particular, well presolves must use the same backend-aware LU as the
    # Schur blocks. Calling lu(A) directly iterates a device CSR matrix on CPU.
    if !solver.reuse_memory
        factorization = factorize_linear_system(lu, sys.jac)
    else
        if isnothing(solver.F)
            solver.F = factorize_linear_system(lu, sys.jac)
        else
            refactorize_linear_system!(lu!, solver.F, sys.jac)
        end
        factorization = solver.F
    end
    ldiv!(dx, factorization, r)
    dx .*= -one(eltype(dx))
    @assert all(isfinite, dx) "Linear solve resulted in non-finite values."
    return linear_solve_return()
end

function linear_solve!(
        sys::LinearizedSystem{<:Any, <:StaticSparsityMatrixCSR},
        ::Nothing, ctx::KernelAbstractionsContext, arg...;
        dx = sys.dx, r = sys.r_buffer, kwarg...
    )
    A = sys.jac
    nz = Adapt.adapt(Array, nonzeros(A))
    cols = Adapt.adapt(Array, colvals(A))
    rows = Adapt.adapt(Array, A.rowptr)
    At = SparseMatrixCSC(size(A, 2), size(A, 1), rows, cols, nz)
    # Sparse solves can return a SparseVector for small systems. Normalize the
    # result before copying to a device array so copyto! uses bulk transfer.
    host_dx = collect(-(At' \ Adapt.adapt(Array, r)))
    copyto!(dx, host_dx)
    synchronize(ctx)
    return linear_solve_return()
end
