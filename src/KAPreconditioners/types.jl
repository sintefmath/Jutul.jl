abstract type AbstractCoarsening end
abstract type AbstractInterpolation end

function interpolation_parameters(
        truncation::Real, max_elements::Integer,
        norm_p::Integer; allow_unlimited::Bool
    )
    truncation >= 0 || throw(ArgumentError("truncation must be non-negative"))
    valid_maximum = allow_unlimited ? max_elements >= 0 : max_elements > 0
    maximum_requirement = allow_unlimited ? "non-negative" : "positive"
    valid_maximum || throw(
        ArgumentError(
            "max_elements must be $maximum_requirement"
        )
    )
    norm_p > 0 || throw(ArgumentError("norm_p must be positive"))
    return Float64(truncation), Int(max_elements), Int(norm_p)
end

"""Unsmoothed, strength-based aggregation."""
struct Aggregation <: AbstractCoarsening
    theta::Float64
end
Aggregation(theta::Real = 0.25) = Aggregation(Float64(theta))

"""
    RugeStuben(theta=0.25; second_pass=true)

Classical Ruge-Stuben C/F splitting. The second pass enforces the shared
coarse-neighbor condition for classical interpolation. Disable it to use a
cheaper first-pass split, preferably with Extended+i interpolation.
"""
struct RugeStuben <: AbstractCoarsening
    theta::Float64
    second_pass::Bool
end
RugeStuben(theta::Real = 0.25; second_pass::Bool = true) =
    RugeStuben(Float64(theta), second_pass)

"""Piecewise-constant interpolation for unsmoothed aggregation."""
struct ConstantInterpolation <: AbstractInterpolation end

"""
    ClassicalInterpolation(truncation=0.0, max_elements=0, norm_p=1, rescale=true)

Classical interpolation through strong coarse neighbors. A zero
`max_elements` retains every candidate. By default, truncation compares weight
magnitudes to `truncation` times the largest magnitude, and rescaling preserves
the untruncated row sum. Explicit `norm_p=p` compares the p-th powers instead.
"""
struct ClassicalInterpolation <: AbstractInterpolation
    truncation::Float64
    max_elements::Int
    norm_p::Int
    rescale::Bool
    function ClassicalInterpolation(
            truncation::Real = 0.0, max_elements::Integer = 0,
            norm_p::Integer = 1, rescale::Bool = true
        )
        parameters = interpolation_parameters(
            truncation, max_elements, norm_p; allow_unlimited = true
        )
        return new(parameters..., rescale)
    end
end

"""
    ExtendedIInterpolation(truncation=0.0, max_elements=4, norm_p=1, rescale=true)

Configuration for distance-two Extended+i interpolation. When `rescale` is
enabled, truncation preserves the untruncated interpolation-row sum.
A zero `max_elements` retains every candidate. `norm_p` has the same meaning
as for `ClassicalInterpolation`.
"""
struct ExtendedIInterpolation <: AbstractInterpolation
    truncation::Float64
    max_elements::Int
    norm_p::Int
    rescale::Bool
    function ExtendedIInterpolation(
            truncation::Real = 0.0, max_elements::Integer = 4,
            norm_p::Integer = 1, rescale::Bool = true
        )
        parameters = interpolation_parameters(
            truncation, max_elements, norm_p; allow_unlimited = true
        )
        return new(parameters..., rescale)
    end
end

"""
    TwoStageExtendedIInterpolation(; truncation=0.0, max_elements=0,
        norm_p=1, rescale=true, stage_truncation=0.0, stage_max_elements=0)

Hypre's two-stage Extended+i aggressive interpolation (`agg_interp_type=1`).
Build P1 from fine points to the first coarse set, then partial Extended+i P2
from that set to the final coarse set using the original matrix. Truncate the
product P1*P2 with `truncation` and `max_elements`. The independent `stage_*`
parameters control both factors (hypre's AggP12 controls); zero row limits
mean unlimited. This variant is only valid for `aggressive_interpolation`.
"""
struct TwoStageExtendedIInterpolation <: AbstractInterpolation
    stage::ExtendedIInterpolation
    final::ExtendedIInterpolation
end

function TwoStageExtendedIInterpolation(;
        truncation::Real = 0.0, max_elements::Integer = 0,
        norm_p::Integer = 1, rescale::Bool = true,
        stage_truncation::Real = 0.0, stage_max_elements::Integer = 0
    )
    return TwoStageExtendedIInterpolation(
        ExtendedIInterpolation(stage_truncation, stage_max_elements, norm_p, rescale),
        ExtendedIInterpolation(truncation, max_elements, norm_p, rescale)
    )
end

"""Hybrid modified independent-set coarsening."""
struct HMIS <: AbstractCoarsening
    theta::Float64
end

HMIS(theta::Real = 0.5) = HMIS(Float64(theta))

"""Parallel modified independent-set coarsening with on-backend AMG setup."""
struct PMIS <: AbstractCoarsening
    theta::Float64
end

PMIS(theta::Real = 0.5) = PMIS(Float64(theta))

default_interpolation(::Aggregation) = ConstantInterpolation()
default_interpolation(::RugeStuben) = ClassicalInterpolation()
default_interpolation(::HMIS) = ExtendedIInterpolation()
default_interpolation(::PMIS) = ExtendedIInterpolation()

"""
    AMGOptions(; coarsening=HMIS(), interpolation=default_interpolation(coarsening), ...)

Configuration for the backend-portable AMG hierarchy. Interpolation is an
independent hierarchy option whose default follows the coarsening method:
piecewise constant for aggregation, classical for Ruge-Stuben, and Extended+i
for HMIS. `aggressive_levels` applies a second coarsening pass to that many
levels, starting at the finest level. Its default of zero disables aggressive
coarsening. `aggressive_num_paths=1` retains every direct or distance-two path
in the second strength graph; larger values require more paths and reduce
aggressiveness. This option applies to RS and HMIS, not aggregation.
`aggressive_interpolation=nothing` uses two-stage Extended+i, inheriting ordinary
truncation and row limits for the final product while leaving both factors
untruncated. Supply `TwoStageExtendedIInterpolation(...)` for independent factor
and product controls.

`strength_type` is shared by all coarsening methods: `:signed` uses only
off-diagonal entries opposite in sign to the diagonal, `:absolute` uses all
off-diagonal magnitudes, and the default `:signed_fallback` uses signed
strength unless a row has no opposite-sign entries, then uses magnitudes.
HMIS with classical interpolation receives the classical second-pass repair.

`galerkin_storage` chooses how to evaluate the coarse operator `C = P'*A*P`.
The reset's `reuse` mode controls which hierarchy data carry over.

* `:map` (default) groups the contributing triples by coarse entry so each
  entry can be refreshed from its own list of indices into `A` and `P`.
* `:factorized` stores compact row-local maps for `B = A*P` and `C = P'*B`.
  Each backend shares one scratch buffer for the values of `B` across levels.
* `:none` computes `P'*A*P` directly from the CSR arrays into the coarse
  sparsity pattern. The supported resets are `reuse=:memory` and `reuse=:sparsity`.
"""
struct AMGOptions
    coarsening::AbstractCoarsening
    interpolation::AbstractInterpolation
    smoother::AbstractSmoother
    max_levels::Int
    aggressive_levels::Int
    aggressive_num_paths::Int
    aggressive_interpolation::Union{Nothing, AbstractInterpolation}
    coarse_size::Int
    coarse_solver::Symbol
    coarse_steps::Int
    max_row_sum::Float64
    strength_type::Symbol
    block_size::Int
    cycle::Symbol
    galerkin_storage::Symbol
end

function AMGOptions(;
        coarsening::AbstractCoarsening = HMIS(),
        interpolation::AbstractInterpolation = default_interpolation(coarsening),
        smoother::AbstractSmoother = SPAI0(1, 1.0),
        max_levels::Integer = 100,
        aggressive_levels::Integer = 0,
        aggressive_num_paths::Integer = 1,
        aggressive_interpolation::Union{Nothing, AbstractInterpolation} = nothing,
        coarse_size::Integer = 50,
        coarse_solver::Symbol = :lu,
        coarse_steps::Integer = 8,
        max_row_sum::Real = 0.9,
        strength_type::Symbol = :signed_fallback,
        block_size::Integer = 128,
        cycle::Symbol = :V,
        galerkin_storage::Symbol = :map
    )
    galerkin_storage in (:map, :factorized, :none) ||
        throw(ArgumentError("galerkin_storage must be :map, :factorized, or :none"))
    return AMGOptions(
        coarsening, interpolation, smoother, Int(max_levels),
        Int(aggressive_levels), Int(aggressive_num_paths), aggressive_interpolation,
        Int(coarse_size), coarse_solver, Int(coarse_steps),
        Float64(max_row_sum), strength_type, Int(block_size), cycle, galerkin_storage
    )
end

struct Prolongation{Tv, Ti, RP, CV, NZ}
    rowptr::RP
    colval::CV
    nzval::NZ
    nrow::Int
    ncol::Int
end

struct TransposeMap{Ti, OFF, ROW, IDX}
    offsets::OFF
    fine_rows::ROW
    p_indices::IDX
end

"""
Direct contribution lists for `P'*A*P`. `offsets` delimit the triples for each
coarse nonzero. `p_left`, `a_index`, and `p_right` index the current values of
`P`, `A`, and `P`, respectively. Unit interpolation weights need only `a_index`.
"""
struct GalerkinMap{Ti, OFF, PI, AI, PJ}
    offsets::OFF
    p_left::PI
    a_index::AI
    p_right::PJ
end

"""
Scatter map for one CSR product. `offsets` delimit each row's terms in CSR
traversal order. Each entry in `destinations` is a zero-based index within
the corresponding output row.
"""
struct GalerkinProductMap{O, D}
    offsets::O
    destinations::D
end

"""
Gather map for one CSR product. `offsets` delimit each row's terms in `sources`.
`starts` gives a zero-based start within that slice for each output nonzero.
If two output columns have three and one terms, their starts are `[0, 3]`.
The next row's offset supplies the end of the last column's terms.
Each source packs the left entry's row-local index in its upper bits and the
right entry's row-local index in its lower bits.
"""
struct GalerkinGatherMap{O, P, S}
    offsets::O
    starts::P
    sources::S
end

"""Maps for `B = A*P` and `C = P'*B`, plus the CSR row pointers and size of `B`'s value buffer."""
struct FactorizedGalerkin{RP, L, R}
    rowptr::RP
    intermediate_nnz::Int
    first::L
    second::R
end

"""Cached sparse LU state for a CPU coarse grid."""
mutable struct CoarseLUState{M, F, Map}
    matrix::M
    factors::F
    csr_to_csc::Map
end

"""Backend-native dense LU factorization for a coarse grid."""
mutable struct DenseLUState{F}
    factorization::F
end

"""Sparse LU for a fixed CSR pattern."""
mutable struct SparseLU{F}
    factorization::F
end

"""Standard host LU fallback for backends without a native dense LU overload."""
mutable struct HostLUState{F, V, RP, CV, B}
    factorization::F
    values::V
    rowptr::RP
    colval::CV
    rhs::B
end

mutable struct AMGLevel{Tv, Ti}
    A::Any
    P::Any
    Pt::Any
    galerkin::Any
    smoother::Any
    coarse_solver::Any
    residual::Any
    correction::Any
    rhs::Any
    cf::Any
    coarse_map::Any
    strength::Any
    aggressive::Any
end

"""Host scratch and staging storage retained across symbolic rebuilds."""
mutable struct SetupWorkspace{Tv, Ti}
    ti1::Vector{Ti}
    ti2::Vector{Ti}
    ti3::Vector{Ti}
    int1::Vector{Int}
    int2::Vector{Int}
    int3::Vector{Int}
    int4::Vector{Int}
    int5::Vector{Int}
    real1::Vector{Float64}
    values::Vector{Tv}
    bool1::Vector{Bool}
    markers::Vector{Ti}
    interpolation_cols::Vector{Vector{Ti}}
    interpolation_vals::Vector{Vector{Tv}}
    galerkin_cols::Vector{Vector{Ti}}
    stage_matrix1::Any
    stage_matrix2::Any
    stage_prolongation::Any
    stage_transpose::Any
    stage_galerkin::Any
    stage_cf::Vector{Int8}
    stage_coarse_map::Vector{Ti}
    stage_strength::Vector{Bool}
    pmis_buffers::Dict{Symbol, Any}
end

function SetupWorkspace(::Type{Tv}, ::Type{Ti}) where {Tv, Ti}
    nt = Threads.maxthreadid()
    return SetupWorkspace{Tv, Ti}(
        Ti[], Ti[], Ti[], Int[], Int[], Int[], Int[], Int[], Float64[], Tv[], Bool[], Ti[],
        [sizehint!(Ti[], 32) for _ in 1:nt],
        [sizehint!(Tv[], 32) for _ in 1:nt],
        [sizehint!(Ti[], 64) for _ in 1:nt],
        nothing, nothing, nothing, nothing, nothing, Int8[], Ti[], Bool[],
        Dict{Symbol, Any}(),
    )
end

"""Reusable AMG hierarchy and Krylov-compatible left preconditioner."""
mutable struct AMGHierarchy{Tv, Ti}
    levels::Vector{AMGLevel{Tv, Ti}}
    workspace::SetupWorkspace{Tv, Ti}
    options::AMGOptions
    backend::Any
    block_size::Int
    pattern_rowptr::AbstractVector{Ti}
    pattern_colval::AbstractVector{Ti}
    last_iterations::Int
    last_residual::Float64
    pending_replaced_storage::Int
end

Base.size(H::AMGHierarchy) = size(H.levels[1].A)
Base.size(H::AMGHierarchy, d::Integer) = size(H.levels[1].A, d)
Base.eltype(::Type{<:AMGHierarchy{Tv}}) where {Tv} = Tv
Base.eltype(::AMGHierarchy{Tv}) where {Tv} = Tv
