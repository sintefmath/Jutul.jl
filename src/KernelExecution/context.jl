"""
    KernelAbstractionsContext(backend; float_type=Float64, index_type=Int,
                              linear_float_type=float_type,
                              linear_index_type=index_type,
                              matrix_layout=EquationMajorLayout(),
                              workgroupsize=nothing,
                              minbatch=minbatch(nothing),
                              use_kernels_for_secondary=!is_cpu_backend,
                              secondary_scheme=:flat,
                              reduce_memory=true, use_vendor_linalg=true)

Execution context for a [`SimulationModel`](@ref) or [`MultiModel`](@ref) on a
KernelAbstractions backend. Build the model and [`Simulator`](@ref) on the CPU,
then use [`transfer_to_backend`](@ref) to adapt the completed simulator. A
multimodel application can select host evaluation, device assembly, or fully
host-side execution per submodel through
`DeviceExecutionMode`.

`minbatch` is the minimum number of entries per CPU batch. CPU loops use
ThreadTeams and execute directly when there is only one batch. Accelerator
backends launch KernelAbstractions kernels.

`workgroupsize` accepts a positive size or `nothing` or `0` for automatic
kernel launch sizing. Operations that require a concrete size use 32 in
automatic mode.

`use_kernels_for_secondary` controls whether secondary properties use
KernelAbstractions kernels. It defaults to `false` for the CPU backend, where
the regular host-parallel path is generally preferable, and to `true` for
accelerator backends, which require kernel evaluation for device arrays.

`secondary_scheme` selects among `:flat` (default),
`:fused` (CPU cache tiling or one kernel per entity type), or `:strided`
(up to four interleaved CPU batches per worker). Fused updates require
entity-local dependencies. Strided updates require
`use_kernels_for_secondary=false`. See [`secondary_scheme`](@ref).

`float_type` and `index_type` select assembly and state storage. The
`linear_float_type` and `linear_index_type` keywords select the linearized
system and solver storage, and default to the corresponding assembly types.

With `reduce_memory=true`, TPFA conservation laws without face-variable fluxes
use fused equation assembly, computing cell half-face flux values on the fly
instead of retaining them in backend storage.

`use_vendor_linalg=true` uses cuSPARSE on CUDA and rocSPARSE on AMDGPU for
supported sparse matrix-vector products. Vendor descriptors, analysis and
workspace are retained for repeated products with the same matrix, including
in-place updates of its values. Set it to `false` to use KA kernels instead.
"""
struct KernelAbstractionsContext{B, F, I, L, LF, LI, S} <: GPUJutulContext
    backend::B
    matrix_layout::L
    workgroupsize::Int
    minbatch::Int
    use_kernels_for_secondary::Bool
    reduce_memory::Bool
    use_vendor_linalg::Bool
    nthreads::Int
end

function KernelAbstractionsContext(
        backend;
        float_type::Type{F} = Float64,
        index_type::Type{I} = Int,
        linear_float_type::Type{LF} = float_type,
        linear_index_type::Type{LI} = index_type,
        nthreads = Threads.nthreads(),
        use_kernels_for_secondary = missing,
        secondary_scheme = :flat,
        matrix_layout = EquationMajorLayout(),
        workgroupsize = nothing,
        minbatch = 1000,
        reduce_memory = true,
        use_vendor_linalg::Bool = false
    ) where {F, I, LF, LI}
    if !(backend isa KernelAbstractions.Backend)
        throw(ArgumentError("backend must be a KernelAbstractions.Backend"))
    end
    if !(F <: AbstractFloat)
        throw(ArgumentError("float_type must be an AbstractFloat type"))
    end
    if !(I <: Integer) || I === Bool
        throw(ArgumentError("index_type must be a non-Bool Integer type"))
    end
    if !(LF <: AbstractFloat)
        throw(ArgumentError("linear_float_type must be an AbstractFloat type"))
    end
    if !(LI <: Integer) || LI === Bool
        throw(ArgumentError("linear_index_type must be a non-Bool Integer type"))
    end
    if isnothing(workgroupsize)
        workgroupsize = 0
    elseif workgroupsize < 0
        throw(ArgumentError("workgroupsize must be non-negative"))
    end
    if minbatch <= 0
        throw(ArgumentError("minbatch must be positive"))
    end
    if ismissing(use_kernels_for_secondary)
        use_kernels_for_secondary = !(backend isa KernelAbstractions.CPU)
    end
    if !use_kernels_for_secondary &&
            !(backend isa KernelAbstractions.CPU)
        throw(
            ArgumentError(
                "use_kernels_for_secondary=false requires a CPU backend"
            )
        )
    end
    check_secondary_scheme(secondary_scheme)
    if secondary_scheme == :strided && use_kernels_for_secondary
        throw(ArgumentError("secondary_scheme=$secondary_scheme requires host evaluation on a CPU backend"))
    end
    return KernelAbstractionsContext{typeof(backend), F, I, typeof(matrix_layout), LF, LI, secondary_scheme}(
        backend, matrix_layout, Int(workgroupsize), Int(minbatch),
        use_kernels_for_secondary, reduce_memory, use_vendor_linalg, Int(nthreads)
    )
end

function workgroupsize(ctx::KernelAbstractionsContext, default = 32)
    sz = ctx.workgroupsize
    if sz == 0
        return default
    else
        return sz
    end
end

function context_kernel(kernel, ctx::KernelAbstractionsContext)
    sz = workgroupsize(ctx, nothing)
    if isnothing(sz)
        # Omitting the size selects a dynamic kernel; passing nothing is invalid.
        return kernel(ctx.backend)
    else
        return kernel(ctx.backend, sz)
    end
end

float_type(::KernelAbstractionsContext{B, F}) where {B, F} = F
index_type(::KernelAbstractionsContext{B, F, I}) where {B, F, I} = I
linear_float_type(::KernelAbstractionsContext{B, F, I, L, LF}) where {B, F, I, L, LF} = LF
linear_index_type(::KernelAbstractionsContext{B, F, I, L, LF, LI}) where {B, F, I, L, LF, LI} = LI
nzval_index_type(ctx::KernelAbstractionsContext) = index_type(ctx)
matrix_layout(ctx::KernelAbstractionsContext) = ctx.matrix_layout
nthreads(ctx::KernelAbstractionsContext) = ctx.nthreads
minbatch(ctx::KernelAbstractionsContext) = ctx.minbatch
context_secondary_scheme(::KernelAbstractionsContext{B, F, I, L, LF, LI, S}) where {B, F, I, L, LF, LI, S} = S

function synchronize(ctx::KernelAbstractionsContext)
    if applicable(KernelAbstractions.synchronize, ctx.backend)
        KernelAbstractions.synchronize(ctx.backend)
    end
    return ctx
end

KernelAbstractions.get_backend(ctx::KernelAbstractionsContext) = ctx.backend
is_cpu_backend(ctx::KernelAbstractionsContext) = ctx.backend isa KernelAbstractions.CPU

function Base.adjoint(ctx::KernelAbstractionsContext)
    return with_matrix_layout(ctx, adjoint(matrix_layout(ctx)))
end

function with_matrix_layout(ctx::KernelAbstractionsContext, layout)
    return KernelAbstractionsContext(
        ctx.backend;
        float_type = float_type(ctx),
        index_type = index_type(ctx),
        linear_float_type = linear_float_type(ctx),
        linear_index_type = linear_index_type(ctx),
        matrix_layout = layout,
        workgroupsize = workgroupsize(ctx, nothing),
        minbatch = minbatch(ctx),
        nthreads = nthreads(ctx),
        use_kernels_for_secondary = ctx.use_kernels_for_secondary,
        secondary_scheme = context_secondary_scheme(ctx),
        reduce_memory = ctx.reduce_memory,
        use_vendor_linalg = ctx.use_vendor_linalg
    )
end

function linear_solver_context(ctx::KernelAbstractionsContext)
    if linear_float_type(ctx) === float_type(ctx) &&
            linear_index_type(ctx) === index_type(ctx)
        return ctx
    end
    return KernelAbstractionsContext(
        ctx.backend;
        float_type = linear_float_type(ctx),
        index_type = linear_index_type(ctx),
        matrix_layout = matrix_layout(ctx),
        workgroupsize = workgroupsize(ctx, nothing),
        minbatch = minbatch(ctx),
        nthreads = nthreads(ctx),
        use_kernels_for_secondary = ctx.use_kernels_for_secondary,
        secondary_scheme = context_secondary_scheme(ctx),
        reduce_memory = ctx.reduce_memory,
        use_vendor_linalg = ctx.use_vendor_linalg
    )
end


@kernel function threaded_loop_kernel(f)
    index = @index(Global)
    f(index)
end

function launch_threaded_loop(
        f, n, ctx::KernelAbstractionsContext;
        cpu_minbatch::Int = minbatch(ctx)
    )
    if n <= 0
        return nothing
    end
    if is_cpu_backend(ctx)
        batches = clamp(n ÷ cpu_minbatch, 1, nthreads(ctx))
        threaded_loop_minbatch(f, n, batches, cpu_minbatch, :batch)
        return nothing
    end
    kernel! = context_kernel(threaded_loop_kernel, ctx)
    return kernel!(f; ndrange = n)
end

function wait_for_kernel(event, ctx::KernelAbstractionsContext)
    if isnothing(event)
        # ROCBackend queues work without returning an event. Waiting must still
        # finish the launch and report device exceptions at the calling operation.
        is_cpu_backend(ctx) || synchronize(ctx)
    else
        wait(event)
    end
    return nothing
end

function threaded_loop(f, n, ctx::KernelAbstractionsContext; do_wait = true)
    event = launch_threaded_loop(f, n, ctx)
    if do_wait && n > 0
        wait_for_kernel(event, ctx)
    end
    return nothing
end

function threaded_loop_minbatch(
        f, n, ctx::KernelAbstractionsContext,
        cpu_minbatch::Int = minbatch(ctx);
        do_wait::Bool = true
    )
    if !is_cpu_backend(ctx)
        return threaded_loop(f, n, ctx; do_wait = do_wait)
    end
    event = launch_threaded_loop(f, n, ctx; cpu_minbatch = cpu_minbatch)
    if do_wait && n > 0
        wait_for_kernel(event, ctx)
    end
    return nothing
end

@kernel function secondary_variable_update_kernel!(
        dest, var, model,
        @Const(dependencies)
    )
    i = @index(Global)
    Jutul.update_secondary_variable!(dest, var, model, dependencies, i:i)
end

function secondary_variable_loop!(state, model, k::Symbol, ctx::KernelAbstractionsContext; do_wait = true)
    dest = state[k]
    n = length(Jutul.entity_eachindex(dest))
    if n == 0
        return nothing
    end
    var = model[k]
    deps = Tuple(Jutul.get_dependencies(var, model))
    dependencies = NamedTuple{deps}(ntuple(i -> state[deps[i]], length(deps)))
    kernel! = context_kernel(secondary_variable_update_kernel!, ctx)
    event = kernel!(dest, var, model, dependencies; ndrange = n)
    if do_wait
        wait_for_kernel(event, ctx)
    end
    return event
end

@kernel function fused_secondary_variable_update_kernel!(state, model, vars, names)
    i = @index(Global)
    foreach(names) do name
        Jutul.update_secondary_variable_tile!(state, model, vars, name, i:i)
    end
end

function fused_secondary_variable_loop!(state, model, vars, names, count, ctx)
    kernel! = context_kernel(fused_secondary_variable_update_kernel!, ctx)
    event = kernel!(state, model, vars, names; ndrange = count)
    wait_for_kernel(event, ctx)
    return nothing
end
