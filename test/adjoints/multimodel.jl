using Jutul, Test

# Two variables per cell make the block layout and its adjoint permutation
# nontrivial, while this coupled linear ODE needs no application package.
struct MultipleRHSTestSystem <: Jutul.JutulSystem end
struct MultipleRHSTestEquation <: Jutul.DiagonalEquation end
Jutul.local_discretization(::MultipleRHSTestEquation, i) = nothing

function Jutul.select_primary_variables!(vars, ::MultipleRHSTestSystem, model)
    vars[:X] = XVar()
    return vars[:Y] = XVar()
end

Jutul.select_parameters!(vars, ::MultipleRHSTestSystem, model) = vars[:K] = XVar()
Jutul.select_equations!(eqs, ::MultipleRHSTestSystem, model) = eqs[:ode] = MultipleRHSTestEquation()
Jutul.number_of_equations_per_entity(model::SimulationModel, ::MultipleRHSTestEquation) = 2

function Jutul.update_equation_in_entity!(out, i, state, state0, ::MultipleRHSTestEquation, model, dt, disc = nothing)
    x, y, k = state.X[i], state.Y[i], state.K[i]
    out[1] = (x - state0.X[i]) / dt + k * x + 0.4 * y
    return out[2] = (y - state0.Y[i]) / dt - 0.2 * x + (1 + k) * y
end

struct MultipleRHSTestCrossTerm <: AdditiveCrossTerm end
Jutul.local_discretization(::MultipleRHSTestCrossTerm, i) = nothing
Jutul.symmetry(::MultipleRHSTestCrossTerm) = Jutul.CTSkewSymmetry()

function Jutul.update_cross_term_in_entity!(
        out, i, target, target0, source, source0,
        model_t, model_s, ::MultipleRHSTestCrossTerm, eq, dt, disc = nothing
    )
    out[1] = 0.3 * (target.X[i] - source.X[i])
    return out[2] = 0.7 * (target.Y[i] - source.Y[i])
end

function multiple_rhs_test_case(k = [0.8, 1.2, 0.5, 1.5]; groups = false, block = false, reduction = :schur_apply)
    layout = block ? Jutul.BlockMajorLayout() : Jutul.EquationMajorLayout()
    context = DefaultContext(matrix_layout = layout)
    domain = DiscretizedDomain(CartesianMesh((2,)))
    a = SimulationModel(domain, MultipleRHSTestSystem(); context)
    # Schur elimination uses scalar LU; keep the eliminated group scalar even
    # when the retained group uses 2x2 blocks (as in a reservoir/well system).
    b = SimulationModel(domain, MultipleRHSTestSystem(); context = groups ? DefaultContext() : context)
    model = MultiModel(
        (A = a, B = b);
        groups = groups ? [1, 2] : nothing,
        reduction = groups ? reduction : nothing,
        context = groups ? DefaultContext() : context
    )
    add_cross_term!(model, MultipleRHSTestCrossTerm(); target = :A, source = :B, equation = :ode)
    state0 = setup_state(
        model;
        A = setup_state(a; X = [1.0, 2.0], Y = [0.2, -0.5]),
        B = setup_state(b; X = [-1.0, 0.3], Y = [0.7, 1.1])
    )
    parameters = setup_parameters(
        model;
        A = setup_parameters(a; K = k[1:2]), B = setup_parameters(b; K = k[3:4])
    )
    return JutulCase(model, [0.25, 0.75, 1.5], setup_forces(model); state0, parameters)
end

function multiple_rhs_objectives(model, state, dt, step_info, forces)
    # Like grad_vec.jl: a mismatch objective and twice that objective. The third
    # component has an independent derivative to catch RHS reuse/reordering.
    mismatch, other = 0.0, 0.0
    for i in 1:2
        mismatch += (state[:A][:X][i] - 0.4)^2 + (state[:B][:Y][i] + 0.2)^2
        other += state[:A][:Y][i]^2 + 3 * state[:B][:X][i]^2
    end
    return dt .* [mismatch, 2 * mismatch, other]
end

function multiple_rhs_numerical_gradient(k)
    function objective(x)
        case = multiple_rhs_test_case(x)
        result = simulate(case; info_level = -1)
        return sum(
            multiple_rhs_objectives(case.model, s, dt, nothing, case.forces)
                for (s, dt) in zip(result.states, case.dt)
        )
    end
    return reduce(
        vcat, map(eachindex(k)) do i
            kp, km = copy(k), copy(k)
            kp[i] += 1.0e-5
            km[i] -= 1.0e-5
            permutedims((objective(kp) - objective(km)) / 2.0e-5)
        end
    )
end

@testset "Multimodel scalar and vector objective adjoints" begin
    k = [0.8, 1.2, 0.5, 1.5]
    numerical = multiple_rhs_numerical_gradient(k)
    for (groups, block, iterative, reduction) in (
            (false, false, false, nothing),
            (false, false, true, nothing),
            (false, true, true, nothing),
            (true, false, true, nothing),
            (true, true, true, nothing),
            (true, false, true, :schur_apply),
            (true, true, true, :schur_apply),
        )
        @testset "groups=$groups / block=$block / iterative=$iterative / reduction=$reduction" begin
            case = multiple_rhs_test_case(k; groups, block, reduction)
            solver() = iterative ? GenericKrylov(; relative_tolerance = 1.0e-12, absolute_tolerance = 1.0e-14) : LUSolver()
            result = simulate(case; info_level = -1, linear_solver = solver())
            for nobj in (nothing, 1, 3)
                @testset "n_objective=$nobj" begin
                    objective = if isnothing(nobj)
                        (args...) -> first(multiple_rhs_objectives(args...))
                    else
                        (args...) -> multiple_rhs_objectives(args...)[1:nobj]
                    end
                    grad = solve_adjoint_sensitivities(
                        case, result, objective;
                        n_objective = nobj, linear_solver = solver(), raw_output = true, info_level = -1
                    )
                    expected = isnothing(nobj) ? numerical[:, 1] : numerical[:, 1:nobj]
                    @test size(grad) == size(expected)
                    @test grad ≈ expected rtol = 1.0e-6 atol = 1.0e-8
                    if nobj == 3
                        @test grad[:, 2] ≈ 2 .* grad[:, 1]
                        @test !isapprox(grad[:, 3], grad[:, 1])
                    end
                end
            end
        end
    end
    @testset "Dictionary parameters with a vector objective" begin
        setup_case = (prm, step_info = missing) -> multiple_rhs_test_case(prm["K"]; groups = true, block = true)
        dprm = DictParameters(Dict("K" => k), setup_case; verbose = false)
        free_optimization_parameters!(dprm; rel_min = 0.1, rel_max = 10.0)
        case = setup_case(dprm.parameters)
        sim = Simulator(case)
        solver() = GenericKrylov(; relative_tolerance = 1.0e-12, absolute_tolerance = 1.0e-14)
        config = simulator_config(sim; linear_solver = solver(), info_level = -1)
        _, gradient, cache = parameters_gradient(
            dprm, multiple_rhs_objectives;
            simulator = sim, config, deps = :parameters,
            backend_arg = (linear_solver = solver(),), raw_output = true, output_cache = true
        )
        @test size(gradient) == (4, 3)
        @test gradient ≈ numerical rtol = 1.0e-6 atol = 1.0e-8
        nested = parameters_gradient(dprm, multiple_rhs_objectives; cache)
        @test length(nested) == 3
        for j in 1:3
            @test nested[j]["K"] ≈ numerical[:, j] rtol = 1.0e-6 atol = 1.0e-8
        end
    end
end
