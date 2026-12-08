using Jutul, Test, LinearAlgebra, SparseArrays
using Jutul: SMatrix, SVector

# Count the eliminated-block factorizations without replacing production methods.
mutable struct MultipleRHSCountingFactor
    factor
    updates::Int
end

function Jutul.update_preconditioner!(factor::MultipleRHSCountingFactor, args...)
    factor.updates += 1
    store = Jutul.FactorStore()
    store.factor = factor.factor
    factor.factor = Jutul.update_preconditioner!(store, args...)
    return factor.factor
end

mutable struct MultipleRHSCountingPreconditioner{P} <: Jutul.JutulPreconditioner
    inner::P
    updates::Int
end

function Jutul.update_preconditioner!(
        p::MultipleRHSCountingPreconditioner, sys::Jutul.JutulLinearSystem,
        context, model, storage, recorder, executor
    )
    p.updates += 1
    return Jutul.update_preconditioner!(p.inner, sys, context, model, storage, recorder, executor)
end

function Jutul.linear_operator(p::MultipleRHSCountingPreconditioner, args...)
    return Jutul.linear_operator(p.inner, args...)
end

function multiple_rhs_linear_system(; block = false, reduction = :schur_apply)
    # A nonsymmetric system, with two 2x2 retained blocks and a scalar eliminated
    # group. Its off-diagonal blocks and eliminated RHS are all nonzero.
    a = [6.0 0.4 -0.2 0.3; -0.1 5.0 0.5 -0.2; 0.3 -0.4 7.0 0.6; 0.1 0.2 -0.3 4.0]
    c = [0.4 -0.2; 0.1 0.3; -0.5 0.1; 0.2 0.6]
    d = [-0.3 0.2 0.1 0.4; 0.5 -0.1 0.3 -0.2]
    e = [3.0 0.2; -0.1 2.0]
    matrix = [a c; d e]
    r, dx = zeros(6), zeros(6)
    a_layout = block ? Jutul.BlockMajorLayout() : Jutul.EquationMajorLayout()
    scalar_layout = Jutul.EquationMajorLayout()
    if block
        a_matrix = sparse([SMatrix{2, 2}(a[i:(i + 1), j:(j + 1)]) for i in (1, 3), j in (1, 3)])
        a_r = reinterpret(SVector{2, Float64}, view(r, 1:4))
        a_dx = reinterpret(SVector{2, Float64}, view(dx, 1:4))
    else
        a_matrix, a_r, a_dx = sparse(a), view(r, 1:4), view(dx, 1:4)
    end
    a_sys = LinearizedSystem(a_matrix, a_r, a_dx, nonzeros(a_matrix), view(r, 1:4), view(dx, 1:4), a_layout)
    e_matrix = sparse(e)
    e_sys = LinearizedSystem(e_matrix, view(r, 5:6), view(dx, 5:6), nonzeros(e_matrix), view(r, 5:6), view(dx, 5:6), scalar_layout)
    c_matrix, d_matrix = sparse(c), sparse(d)
    c_sys = Jutul.LinearizedBlock(c_matrix, nonzeros(c_matrix), (block ? 2 : 1, 1), a_layout, scalar_layout, Val(:assembled))
    d_sys = Jutul.LinearizedBlock(d_matrix, nonzeros(d_matrix), (1, block ? 2 : 1), scalar_layout, a_layout, Val(:assembled))
    counts = MultipleRHSCountingFactor(nothing, 0)
    base = MultiLinearizedSystem([a_sys c_sys; d_sys e_sys], DefaultContext(), scalar_layout; r, dx, reduction)
    sys = MultiLinearizedSystem{typeof(scalar_layout)}(
        base.subsystems, base.r, base.dx,
        base.r_buffer, base.dx_buffer, base.reduction, counts, scalar_layout, base.schur_buffer
    )
    return sys, matrix, counts
end

@testset "Multimodel linear solves with multiple RHS" begin
    model = SimulationModel(ScalarTestDomain(), ScalarTestSystem())
    rhs = [1.0 -2.0 0.0; -0.5 3.0 0.0; 2.0 0.1 0.0; -1.0 0.7 0.0; 0.3 -0.4 0.0; 1.2 2.0 0.0]
    for block in (false, true), reduction in (nothing, :schur_apply), nrhs in (nothing, 1, 3)
        @testset "block=$block / reduction=$reduction / nrhs=$nrhs" begin
            sys, matrix, counts = multiple_rhs_linear_system(; block, reduction)
            # A real block diagonal preconditioner on the retained group.
            prec = isnothing(reduction) ? nothing : MultipleRHSCountingPreconditioner(JacobiPreconditioner(), 0)
            solver = GenericKrylov(; preconditioner = prec, relative_tolerance = 1.0e-12, absolute_tolerance = 1.0e-14)
            workspace = nothing
            for solve_no in 1:2
                # Change both the Jacobian and RHS to check that preparation is
                # repeated once on the next solve, rather than cached forever.
                scale = Float64(solve_no)
                if solve_no == 2
                    for subsystem in sys.subsystems
                        nonzeros(subsystem.jac) .*= 2
                    end
                end
                r = isnothing(nrhs) ? rhs[:, 1] ./ scale : rhs[:, 1:nrhs] ./ scale
                original_rhs = copy(r)
                out = fill(NaN, size(r))
                if isnothing(nrhs)
                    sys.r_buffer .= r
                    Jutul.linear_solve!(sys, solver, model; dx = out)
                else
                    Jutul.linear_solve!(sys, solver, model; dx = out, r)
                end
                @test out ≈ -(scale .* matrix) \ original_rhs rtol = 1.0e-10 atol = 1.0e-12
                @test norm((scale .* matrix) * out + original_rhs) <= 1.0e-10 * max(norm(original_rhs), 1.0)
                @test r == original_rhs
                @test counts.updates == (isnothing(reduction) ? 0 : solve_no)
                if !isnothing(prec)
                    @test prec.updates == solve_no
                end
                if isnothing(workspace)
                    workspace = solver.storage
                else
                    @test solver.storage === workspace
                end
            end
        end
    end
end
