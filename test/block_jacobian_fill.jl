using Jutul, Test
using KernelAbstractions: CPU

@testset "Block Jacobian filling" begin
    derivatives = reshape(collect(1.0:18.0), 3, 3, 2)
    for adjoint in (false, true)
        context = DefaultContext(; matrix_layout = Jutul.BlockMajorLayout(adjoint))
        cache = CompactAutoDiffCache(3, 2, 3; context)
        cache.jacobian_positions.first_positions .= [1 10]
        T = eltype(cache.entries)
        for cell in 1:2, equation in 1:3
            partials = Jutul.ForwardDiff.Partials(Tuple(derivatives[equation, :, cell]))
            cache.entries[equation, cell] = T(Float64(10cell + equation), partials)
        end

        jacobian, residual = zeros(18), zeros(6)
        Jutul.fill_equation_entries!(jacobian, residual, (; context), cache)
        expected = if adjoint
            permutedims(derivatives, (2, 1, 3))
        else
            derivatives
        end
        @test jacobian == vec(expected)
        @test residual == [11, 21, 12, 22, 13, 23]

        blocks = zeros(Jutul.SMatrix{3, 3, Float64, 9}, 2)
        jac = Jutul.StaticSparsityMatrixCSR(blocks, [1, 2], [1, 2, 3], 2, 2, CPU())
        r, dx = zeros(6), zeros(6)
        system = LinearizedSystem(jac, r, dx, vec(reinterpret(reshape, Float64, blocks)), r, dx, matrix_layout(context))
        ka_context = KernelAbstractionsContext(CPU(); matrix_layout = matrix_layout(context))
        adapted = Jutul.Adapt.adapt(ka_context, system)
        buffer = adapted.jac_buffer
        @test parent(buffer) === Jutul.nonzeros(adapted.jac)
        for cell in 1:2
            positions = Jutul.jacobian_position_block(cache.jacobian_positions, cell, 3)
            Jutul.update_jacobian_block!(buffer, positions, Jutul.SMatrix{3, 3}(derivatives[:, :, cell]))
        end
        @test collect(buffer) == vec(expected)

        flux = CompactAutoDiffCache(3, 3, 3; context)
        flux.jacobian_positions.first_positions .= [19 0 28]
        flux.entries .= hcat(-0.5cache.entries[:, 1], 0.25cache.entries[:, 2], -0.5cache.entries[:, 1])
        jacobian, residual = zeros(36), zeros(3, 2)
        for cell in 1:2
            Jutul.fill_conservation_eq!(jacobian, residual, cell, cache, flux, [1, 3, 4], Val(3), Val(3))
        end
        d1, d2 = derivatives[:, :, 1], derivatives[:, :, 2]
        expected = cat(0.5d1 + 0.25d2, d2 - 0.5d1, 0.5d1, 0.5d1; dims = 3)
        if adjoint
            expected = permutedims(expected, (2, 1, 3))
        end
        @test jacobian == vec(expected)
        @test residual == [10.75 15.5; 11.5 16.0; 12.25 16.5]
    end
end

@testset "Reset cross-term Jacobian entries" begin
    for groups in (nothing, [1, 2, 3]), adjoint in (false, true)
        layout = EquationMajorLayout(adjoint)
        context = ParallelCSRContext(; matrix_layout = layout)
        scalar_model() = SimulationModel(ScalarTestDomain(), ScalarTestSystem(); context)
        model = MultiModel((A = scalar_model(), B = scalar_model(), C = scalar_model()); groups, context)
        for _ in 1:2
            add_cross_term!(model, ScalarTestCrossTerm(); target = :A, source = :B, equation = :test_equation)
        end
        state0 = setup_state(model; A = Dict(:XVar => 2.0), B = Dict(:XVar => -1.0), C = Dict(:XVar => 3.0))
        sim = transfer_to_backend(Simulator(model; state0), CPU())
        storage, model = sim.storage, sim.model
        lsys = storage.LinearizedSystem
        positions = storage.jacobian_reset_positions
        buffers = map(block -> block.jac_buffer, Jutul.jacobian_subsystems(lsys))
        @test sum(length, positions) == 4
        for buffer in buffers
            fill!(buffer, 17.0)
        end
        Jutul.reset_jacobian_entries!(lsys, positions, model.context)
        @test sort(vcat(buffers...)) == [0, 0, 0, 0, 17]

        Jutul.update_state_dependents!(storage, model, 1.0, setup_forces(model))
        Jutul.data(storage)[:jacobian_reset_positions] = nothing
        Jutul.update_linearized_system!(storage, model)
        reference, residual = map(copy, buffers), copy(lsys.r_buffer)
        for buffer in buffers
            fill!(buffer, 17.0)
        end
        Jutul.data(storage)[:jacobian_reset_positions] = positions
        Jutul.update_linearized_system!(storage, model)
        @test buffers == reference
        @test lsys.r_buffer == residual
    end
end
