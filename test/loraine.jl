using Test
using JuMP
using LinearAlgebra
using SparseArrays
using MultiFloats: Float64x2
import MathOptInterface as MOI
import Loraine

const THETA1 = joinpath(dirname(@__DIR__), "examples", "data", "theta1.dat-s")

@testset "FactoredMatrix multiplication" begin
    for T in (Float32, Float64), Ti in (Int32, Int64)
        M = T[1 2 0; -1 3 4; 0 1 2]
        B = SparseMatrixCSC{T,Ti}(sparse(T[2 0 -1; 0 3 0; 4 0 5]))
        F = Loraine.Solvers.FactoredMatrix(M, Matrix{T}(I, 3, 3), M)
        @test F * B ≈ M * Matrix(B)
        @test B * F ≈ Matrix(B) * M
        @test F * F ≈ M * M
        for (left, right, expected) in (
            (F, B, M * Matrix(B)),
            (B, F, Matrix(B) * M),
            (F, F, M * M),
            (F, M, M * M),
            (M, F, M * M),
        )
            C = zeros(T, 3, 3)
            mul!(C, left, right)
            @test C ≈ expected
            fill!(C, T(2))
            mul!(C, left, right, T(3), T(-2))
            @test C ≈ 3expected .- 4
        end
    end
end

function ip_step_allocations(solver, halpha)
    return @allocated begin
        Loraine.Solvers.myIPstep(solver, halpha)
        Loraine.Solvers.check_convergence(solver)
        nothing
    end
end

@testset "LP iterations preserve timing without allocations" begin
    LS = Loraine.Solvers
    solutions, errors = Vector{Float64}[], NTuple{6,Float64}[]
    for timed in (true, false)
        model = Model(Loraine.Optimizer)
        set_silent(model)
        @variable(model, x <= 2)
        @objective(model, Max, 3x)
        optimize!(model)
        state = unsafe_backend(model).solver
        solver, halpha = state.solver, state.halpha
        solver.to = LS.TimerOutput()
        LS.setup_solver(solver, halpha)
        LS.initial_point(solver)
        # Warm the numerical paths and timer entries before measuring.
        for _ in 1:3
            ip_step_allocations(solver, halpha)
        end
        timed || LS.TimerOutputs.disable_timer!(solver.to)
        sections = ("prepare_W", "predictor", "corrector")
        calls = [LS.TimerOutputs.ncalls(solver.to[name]) for name in sections]
        @test ip_step_allocations(solver, halpha) == 0
        for (name, count) in zip(sections, calls)
            @test LS.TimerOutputs.ncalls(solver.to[name]) == count + Int(timed)
        end
        @test all(isfinite, solver.err)
        push!(solutions, copy(solver.X.x))
        push!(errors, solver.err)
    end
    @test solutions[1] == solutions[2]
    @test errors[1] == errors[2]
end

@testset "loraine" begin
    @testset "direct solver" begin
        model = Loraine.loraine(THETA1, Dict("verb" => 0))
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(model, MOI.PrimalStatus()) == MOI.FEASIBLE_POINT
        @test MOI.get(model, MOI.ObjectiveValue()) ≈ 23 rtol = 1e-6
    end

    # The options are forwarded as `MOI.RawOptimizerAttribute`s
    @testset "iterative solver" begin
        model = Loraine.loraine(THETA1, Dict("verb" => 0, "kit" => 1))
        @test MOI.get(model, MOI.RawOptimizerAttribute("kit")) == 1
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(model, MOI.ObjectiveValue()) ≈ 23 rtol = 1e-6
    end

    @testset "default options" begin
        model = Loraine.loraine(THETA1)
        @test MOI.get(model, MOI.ObjectiveValue()) ≈ 23 rtol = 1e-6
    end

    # The `"dense_condition"` option is consumed by `LRO.Optimizer` which gives
    # it to the constructor of Loraine's solver, building its Schur workspace
    @testset "dense_condition" begin
        for dense in (false, true)
            condition = _ -> dense
            model = Loraine.loraine(
                THETA1,
                Dict("verb" => 0, "dense_condition" => condition),
            )
            @test MOI.get(model, MOI.ObjectiveValue()) ≈ 23 rtol = 1e-6
            # `model` is a `LazyBridgeOptimizer` of a `CachingOptimizer`
            solver = model.model.optimizer.solver.solver
            component = only(solver.workspace.schur_buffer[3])
            @test all(iszero, component.last_dense) == !dense
            fresh = Loraine.LRO.buffer_for_schur_complement(
                solver.workspace.model,
                condition,
            )
            expected = only(fresh[3])
            @test component.last_dense == expected.last_dense
            @test component.permutation == expected.permutation
        end
    end
end

# A 1x1 block has no residual eigenvalues at the default preconditioner rank.
@testset "CG with a 1x1 PSD block" begin
    for preconditioner in (1, 2), aamat in (0, 1), scalar_first in (false, true)
        @testset "preconditioner=$preconditioner aamat=$aamat scalar_first=$scalar_first" begin
            model = Model(Loraine.Optimizer)
            for (key, value) in (
                "kit" => 1,
                "verb" => 0,
                "preconditioner" => preconditioner,
                "aamat" => aamat,
            )
                set_attribute(model, key, value)
            end
            @variable(model, y[1:3])
            @variable(model, z)
            X = [y[1] -1 -1; -1 y[2] -1; -1 -1 y[3]]
            Z = reshape([z], 1, 1)
            for block in (scalar_first ? (Z, X) : (X, Z))
                @constraint(model, block in PSDCone())
            end
            @objective(model, Min, sum(y) + z)
            optimize!(model)
            @test termination_status(model) == MOI.OPTIMAL
            @test objective_value(model) ≈ 6 atol = 1e-5
        end
    end
end

@testset "Direct solver reuses its Newton direction" begin
    model = Model(Loraine.Optimizer)
    set_silent(model)
    set_attribute(model, "kit", 0)
    @variable(model, X[1:2, 1:2] in PSDCone())
    @constraint(model, X[1, 1] == 1)
    @constraint(model, X[2, 2] == 1)
    @objective(model, Min, 2 * X[1, 2])
    optimize!(model)
    @test termination_status(model) == MOI.OPTIMAL
    @test objective_value(model) ≈ -2 atol = 1e-6
    backend = unsafe_backend(model)
    solver, halpha = backend.solver.solver, backend.solver.halpha
    Loraine.Solvers.setup_solver(solver, halpha)
    Loraine.Solvers.initial_point(solver)
    direction = solver.dely
    workspace = solver.chol_work
    for _ in 1:3
        Loraine.Solvers.myIPstep(solver, halpha)
        @test solver.dely === direction
        @test all(isfinite, direction)
        @test solver.dely !== solver.y_buffer
        @test solver.chol_work === workspace
        @test solver.cholBBBB.factors === workspace
        @test solver.BBBB ≈ Matrix(solver.cholBBBB)
    end
end

# Zero Jacobian columns produce a singular Schur matrix, exercising recovery.
function singular_schur_solver()
    LS = Loraine.Solvers
    LRO = LS.LRO
    model = LRO.DualModel(
        [sparse(Matrix{Float64}(I, 2, 2))],
        [spzeros(2, 2) for _ in 1:1, _ in 1:2],
        zeros(2),
        SparseVector{Float64,Int64}(spzeros(0)),
        SparseMatrixCSC{Float64,Int64}(spzeros(2, 0)),
        Int64[2],
    )
    state = LS.Solver{Float64}(model; kit = 0, verb = 0)
    solver, halpha = state.solver, state.halpha
    solver.to = LS.TimerOutput()
    LS.setup_solver(solver, halpha)
    LS.initial_point(solver)
    LS.find_mu(solver)
    LS.prepare_W(solver)
    return solver, halpha
end

function trial_point_allocations(solver, i)
    @allocated Loraine.Solvers.predictor_trial_point!(solver, i)
end
function iterate_update_allocations(solver, i, alpha, beta)
    @allocated Loraine.Solvers.update_iterate!(solver, i, alpha, beta)
end

@testset "Block updates preserve the Newton formulas and storage" begin
    LS = Loraine.Solvers
    solver, _ = singular_schur_solver()
    i = LS.LRO.MatrixIndex(1)
    solver.X[i] .= [3.0 0.2; 0.2 2.0]
    solver.S[i] .= [2.0 -0.1; -0.1 4.0]
    LS.prepare_W(solver)
    solver.delX[1] .= [-0.2 0.03; 0.03 0.1]
    solver.delS[1] .= [0.1 -0.02; -0.02 -0.1]
    solver.alpha[1], solver.beta[1] = 0.3, 0.4
    X, S = copy(solver.X[i]), copy(solver.S[i])
    delX, delS = copy(solver.delX[1]), copy(solver.delS[1])
    W = solver.W[i]
    R =
        W.factor_inv * delX * delS * W.factor +
        W.factor' * delS * delX * W.factor_inv'
    expected = -R ./ (solver.D[1] .+ solver.D[1]')
    Xn, Sn, RNT = solver.Xn[1], solver.Sn[1], solver.RNT[1]
    for _ in 1:2
        LS.predictor_trial_point!(solver, 1)
        @test solver.Xn[1] ≈ X + 0.3delX
        @test solver.Sn[1] ≈ S + 0.4delS
        @test solver.RNT[1] ≈ expected
        @test solver.Xn[1] === Xn
        @test solver.Sn[1] === Sn
        @test solver.RNT[1] === RNT
        @test solver.X[i] == X
        @test solver.S[i] == S
        @test trial_point_allocations(solver, 1) == 0
    end
    Xbuffer, Sbuffer = parent(solver.X[i]), parent(solver.S[i])
    for _ in 1:2
        LS.update_iterate!(solver, 1, 0.2, 0.4)
        X += 0.2delX
        S += 0.4delS
        @test solver.X[i] ≈ X
        @test solver.S[i] ≈ S
        @test parent(solver.X[i]) === Xbuffer
        @test parent(solver.S[i]) === Sbuffer
    end
    @test iterate_update_allocations(solver, 1, 0.2, 0.4) == 0
end

@testset "Schur Cholesky recovery" begin
    solver, halpha = singular_schur_solver()
    workspace = solver.chol_work
    Loraine.Solvers.predictor(solver, halpha)
    @test solver.status == 0
    @test solver.regcount == 1
    @test solver.BBBB ≈ 1e-4 * Matrix{Float64}(I, 2, 2)
    @test solver.cholBBBB.factors === workspace
    @test Matrix(solver.cholBBBB) ≈ solver.BBBB

    solver, halpha = singular_schur_solver()
    solver.regcount = 5
    workspace = solver.chol_work
    Loraine.Solvers.predictor(solver, halpha)
    @test solver.status == 5
    @test solver.regcount == 6
    @test iszero(solver.BBBB)
    @test solver.cholBBBB.factors === workspace
    @test Matrix(solver.cholBBBB) ≈ Matrix{Float64}(I, 2, 2)

    # The step is not taken, so that the last iterate is returned.
    solver, halpha = singular_schur_solver()
    solver.regcount = 5
    X, S, y = copy(solver.X), copy(solver.S), copy(solver.y)
    Loraine.Solvers.myIPstep(solver, halpha)
    @test solver.status == 5
    @test solver.X == X
    @test solver.S == S
    @test solver.y == y
end

@testset "Unboundedness when the linear system cannot be solved" begin
    # maximize y s.t. [1 0; 0 1] - y * A ⪰ 0
    for (a, unbounded) in ((-1.0, true), (1.0, false))
        LS = Loraine.Solvers
        LRO = LS.LRO
        A = sparse([1], [1], [a], 2, 2)
        model = LRO.DualModel(
            [sparse(Matrix{Float64}(I, 2, 2))],
            reshape([A], 1, 1),
            [1.0],
            SparseVector{Float64,Int64}(spzeros(0)),
            SparseMatrixCSC{Float64,Int64}(spzeros(1, 0)),
            Int64[2],
        )
        state = LS.Solver{Float64}(model; kit = 0, verb = 0)
        solver, halpha = state.solver, state.halpha
        solver.to = LS.TimerOutput()
        LS.setup_solver(solver, halpha)
        LS.initial_point(solver)
        # `Rd` is the error of `S = C - A'y`.
        solver.y .= 1e6
        fill!(solver.X, 0)
        fill!(solver.Rd, 0)
        if !unbounded
            # The slack is not positive semidefinite so `Rd` cannot be small.
            solver.Rd[LRO.MatrixIndex(1)][1, 1] = -1e6
        end
        LS.give_up_schur!(solver, "test")
        @test solver.status == (unbounded ? 3 : 5)
        # CG fails for an indefinite operator.
        solver.status = 0
        _, exit_code, _ = LS.solve_cg(
            solver,
            (out, x) -> out .= .-x,
            [1.0],
            LS.MyM_no(solver.to),
        )
        @test exit_code < 0
        @test solver.status == (unbounded ? 3 : 5)
        # A small objective does not show anything.
        solver.y .= 1
        LS.give_up_schur!(solver, "test")
        @test solver.status == 5
    end
end

@testset "Preconditioner that cannot be factorized" begin
    LS = Loraine.Solvers
    model = Loraine.loraine(THETA1, Dict("verb" => 0, "kit" => 1))
    state = unsafe_backend(model).solver
    solver, halpha = state.solver, state.halpha
    solver.to = LS.TimerOutput()
    LS.setup_solver(solver, halpha)
    LS.initial_point(solver)
    LS.find_mu(solver)
    LS.prepare_W(solver)
    # `2W - U * U'` is not positive definite.
    W = solver.W[LS.LRO.MatrixIndex(1)].matrix
    W .= -Matrix(I, size(W)...)
    X, S, y = copy(solver.X), copy(solver.S), copy(solver.y)
    LS.predictor(solver, halpha)
    @test solver.status == 5
    @test solver.X == X
    @test solver.S == S
    @test solver.y == y
end

@testset "Newton scratch across multiple PSD blocks" begin
    for kit in (0, 1)
        model = Model(Loraine.Optimizer)
        set_silent(model)
        set_attribute(model, "kit", kit)
        blocks = Vector{VariableRef}[]
        for d in (3, 4, 1)
            y = @variable(model, [1:d], base_name = "y_$d")
            X = AffExpr[r == c ? y[r] : -1.0 for r in 1:d, c in 1:d]
            @constraint(model, X in PSDCone())
            push!(blocks, y)
        end
        @objective(model, Min, sum(sum(y) for y in blocks))
        optimize!(model)
        @test termination_status(model) == MOI.OPTIMAL
        @test objective_value(model) ≈ 18 atol = 1e-5
        for y in blocks
            @test value.(y) ≈ fill(length(y) - 1, length(y)) atol = 1e-5
        end
    end
end

function iteration_storage(solver)
    return (
        solver.yold,
        solver.dely,
        solver.cg_data,
        solver.D[1],
        solver.Si[1],
        solver.DDsi[1],
        solver.Si_lin,
        solver.delX_lin,
        solver.Xn_lin,
        solver.Sn_lin,
        solver.RNT_lin,
        solver.S_lin_inv,
    )
end

@testset "Scaling invariants and persistent iteration buffers" begin
    for (T, kit) in ((Float64, 0), (Float64, 1), (Float64x2, 0))
        model = GenericModel{T}(Loraine.Optimizer{T})
        set_silent(model)
        set_attribute(model, "kit", kit)
        @variable(model, y[1:3])
        @variable(model, z >= 1)
        @constraint(model, [y[1] -1 -1; -1 y[2] -1; -1 -1 y[3]] in PSDCone())
        @objective(model, Min, sum(y) + z)
        if T == Float64
            optimize!(model)
            @test termination_status(model) == MOI.OPTIMAL
            @test objective_value(model) ≈ T(7) atol = 1e-6
        else
            # LowRankOpt's eigmin-based convergence check needs LAPACK types.
            # Exercise higher-precision iterations without that check.
            MOI.Utilities.attach_optimizer(backend(model))
            MOI.Utilities.attach_optimizer(backend(model).optimizer.model)
        end
        state = unsafe_backend(model).solver
        solver, halpha = state.solver, state.halpha
        LS = Loraine.Solvers
        solver.to = LS.TimerOutput()
        LS.setup_solver(solver, halpha)
        LS.initial_point(solver)
        buffers = iteration_storage(solver)
        preconditioner = halpha.cg_preconditioner
        LS.myIPstep(solver, halpha)
        @test all(a === b for (a, b) in zip(buffers, iteration_storage(solver)))
        if T == Float64 && kit == 0
            ip_step_allocations(solver, halpha)
            @test ip_step_allocations(solver, halpha) == 0
        end
        for _ in 1:2
            LS.prepare_W(solver)
            mat_idx = LS.LRO.MatrixIndex(1)
            W = solver.W[mat_idx]
            tolerance = T == Float64 ? 1e-8 : 1e-18
            @test W.matrix * solver.S[mat_idx] * W.matrix ≈ solver.X[mat_idx] atol =
                tolerance
            @test W.factor_inv * W.factor ≈ Matrix{T}(I, 3, 3) atol = tolerance
            @test solver.Si[1] * solver.S[mat_idx] ≈ Matrix{T}(I, 3, 3) atol =
                tolerance
            LS.myIPstep(solver, halpha)
            @test all(
                a === b for (a, b) in zip(buffers, iteration_storage(solver))
            )
            if kit == 1
                @test halpha.cg_preconditioner.AAAAinvx ===
                      preconditioner.AAAAinvx
                @test halpha.cg_preconditioner.yy === preconditioner.yy
            end
        end
    end
end

function scaling_cholesky_allocations(solver, workspace, X)
    return @allocated begin
        Loraine.Solvers.try_cholesky!(solver, workspace, X, "X")
        nothing
    end
end

@testset "Scaling Cholesky workspace and recovery" begin
    LS = Loraine.Solvers
    solver, _ = singular_schur_solver()
    solver.verb = 0
    for T in (Float32, Float64)
        # Entries far below the rounding of the factor are set to zero so
        # that they cannot become subnormal in the products of the scaling.
        L = T[1 0 0; floatmin(T) 1 0; eps(T) 1 1]
        X = L * L'
        workspace = similar(X)
        factor = LS.try_cholesky!(solver, workspace, X, "X")
        @test factor.U[1, 2] == 0
        @test factor.U[1, 3] == eps(T)
        @test Matrix(factor) ≈ X
    end
    for T in (Float32, Float64), diagonal in (1.0, -1e-6)
        X = Matrix(Diagonal(T[diagonal, 2]))
        workspace = similar(X)
        factor = @inferred LS.try_cholesky!(solver, workspace, X, "X")
        @test factor isa Cholesky{T,Matrix{T}}
        @test factor.factors === workspace
        @test Matrix(factor) ≈ X
        @test isposdef(X)
        @test solver.status == 0
        scaling_cholesky_allocations(solver, workspace, X)
        @test scaling_cholesky_allocations(solver, workspace, X) == 0
    end
    for T in (Float32, Float64)
        # Even 1001 diagonal shifts cannot repair this matrix. The helper
        # must give up with an identity factor and preserve failure status.
        X = Matrix(Diagonal(T[-1, 2]))
        workspace = similar(X)
        solver.status = 0
        factor = @inferred LS.try_cholesky!(solver, workspace, X, "X")
        @test factor isa Cholesky{T,Matrix{T}}
        @test factor.factors === workspace
        @test Matrix(factor) == Matrix{T}(I, 2, 2)
        @test !isposdef(X)
        @test diag(X) ≈ T[-1, 2] .+ T(1001e-5) rtol = 1e-4
        @test solver.status == 4
        # The identity fallback's triangle must remain usable by scaling.
        result = Matrix{T}(I, 2, 2)
        ldiv!(factor.L, result)
        @test result == Matrix{T}(I, 2, 2)
    end
end

@testset "CG retries a failed preconditioner" begin
    solver, _ = singular_schur_solver()
    A = Diagonal([2.0, 3.0])
    b = [2.0, 6.0]
    operator = (out, x) -> mul!(out, A, x)
    # A zero preconditioner makes CG divide 0 by 0 instead of finding a step.
    failed_preconditioner = (out, x) -> fill!(out, 0.0)
    direction, exit_code, _ =
        Loraine.Solvers.solve_cg(solver, operator, b, failed_preconditioner)
    @test exit_code > 0
    @test all(isfinite, direction)
    @test A * direction ≈ b
    @test b == [2.0, 6.0]
    @test direction === solver.dely
    for rhs in (zeros(2), b)
        direction, exit_code, iterations = @inferred Loraine.Solvers.solve_cg(
            solver,
            operator,
            rhs,
            Loraine.Solvers.MyM_no(solver.to),
        )
        @test direction === solver.dely
        @test exit_code > 0
        @test iterations isa Int64
        @test A * direction ≈ rhs
    end
    indefinite_operator = (out, x) -> mul!(out, -A, x)
    @test solver.status == 0
    _, exit_code, _ = Loraine.Solvers.solve_cg(
        solver,
        indefinite_operator,
        b,
        Loraine.Solvers.MyM_no(solver.to),
    )
    @test exit_code < 0
    @test solver.status == 5
end

@testset "CG failure keeps the last iterate" begin
    LS = Loraine.Solvers
    # CG cannot reach the tolerance -1 so it fails: in the predictor if the
    # tolerance is set before the iteration, otherwise in the corrector.
    for in_corrector in (false, true)
        model = Loraine.loraine(THETA1, Dict("verb" => 0, "kit" => 1))
        state = unsafe_backend(model).solver
        solver, halpha = state.solver, state.halpha
        solver.to = LS.TimerOutput()
        LS.setup_solver(solver, halpha)
        LS.initial_point(solver)
        X, S, y = copy(solver.X), copy(solver.S), copy(solver.y)
        # The first iteration uses `tol_cg` as it is.
        solver.iter = 0
        solver.cg_iter_pre = solver.cg_iter_cor = 0
        if in_corrector
            solver.iter = 1
            LS.find_mu(solver)
            LS.prepare_W(solver)
            LS.predictor(solver, halpha)
            LS.sigma_update(solver)
            @test solver.status == 0
            solver.tol_cg = -1.0
            LS.corrector(solver, halpha)
            @test solver.cg_iter_cor > 0
        else
            solver.tol_cg = -1.0
            LS.myIPstep(solver, halpha)
            @test solver.cg_iter_pre > 0
            @test solver.cg_iter_cor == 0
        end
        @test solver.status == 5
        @test solver.X == X
        @test solver.S == S
        @test solver.y == y
    end
end

@testset "CG failure is returned as a status" begin
    model = read_from_file(THETA1)
    set_optimizer(model, Loraine.Optimizer)
    set_silent(model)
    set_attribute(model, "kit", 1)
    # CG cannot reach a negative tolerance.
    set_attribute(model, "tol_cg", -1.0)
    set_attribute(model, "tol_cg_min", -1.0)
    optimize!(model)
    @test termination_status(model) == MOI.INTERRUPTED
    @test all(isfinite, value.(all_variables(model)))
    @test isfinite(objective_value(model))
end

@testset "CG tolerance accounts for the size of the right-hand side" begin
    LS = Loraine.Solvers
    solver, _ = singular_schur_solver()
    solver.tol_cg = 1e-3
    solver.eDIMACS = 1e-6
    target = 1e-7 * (1 + norm(Loraine.LRO.cons_constant(solver.model)))
    # The DIMACS error is not known in the first iteration.
    solver.iter = 1
    solver.err = ntuple(_ -> NaN, 6)
    @test LS.cg_tolerance(solver, [1e6, 0.0]) == solver.tol_cg
    # The residual follows the current error, which may have negative terms.
    solver.iter = 2
    solver.err = (1e-2, 0.0, 0.0, 0.0, -1e-2, 0.0)
    @test LS.cg_tolerance(solver, [1e6, 0.0]) ≈ 200 * target / 1e6
    # Close to the solution, it follows `eDIMACS`.
    solver.err = ntuple(_ -> 1e-7, 6)
    @test (@inferred LS.cg_tolerance(solver, zeros(2))) == solver.tol_cg
    @test LS.cg_tolerance(solver, [1e-6, 0.0]) == solver.tol_cg
    @test LS.cg_tolerance(solver, [1e6, 0.0]) ≈ target / 1e6
    @test LS.cg_tolerance(solver, [1e30, 0.0]) == 4 * eps()

    # Enough distinct eigenvalues that CG needs many iterations.
    n = 50
    solver.dely = zeros(n)
    solver.cg_data = LS.CGData(n, Float64)
    A = Diagonal(collect(range(1.0, 100.0, n)))
    h = fill(1e5, n)
    direction, _, _ = LS.solve_cg(
        solver,
        (out, x) -> mul!(out, A, x),
        h,
        LS.MyM_no(solver.to),
    )
    @test norm(A * direction - h) <= 2 * target
end

@testset "Scaling uses only right singular vectors" begin
    LS = Loraine.Solvers
    for n in (1, 3, 7)
        A = [r == c ? 2.0 + r : sin(r + 2c) / 10 for r in 1:n, c in 1:n]
        original = copy(A)
        gram = similar(A)
        values, V = LS.scaling_svd!(gram, A)
        @test values ≈ svdvals(A)
        @test A' * A * V ≈ V * Diagonal(values .^ 2)
        @test V' * V ≈ Matrix{Float64}(I, n, n)
        @test A == original
    end
end

eigen_allocations(ws, A) = @allocated Loraine.LRO.eigen!(ws, A)
cone_allocations(ws, A) = @allocated Loraine.LRO.eigmin!(ws, A)

@testset "Reusable LAPACK workspaces" begin
    for T in (Float32, Float64), n in (1, 3, 7)
        A = T[r == c ? 2+r : sin(r+2c)/10 for r in 1:n, c in 1:n]
        symmetric = Matrix(Symmetric(A))
        scratch = copy(symmetric)
        ws = Loraine.LRO.EigenWorkspace(scratch)
        expected = eigvals(Symmetric(symmetric))
        for _ in 1:2
            values, vectors = Loraine.LRO.eigen!(
                ws,
                copyto!(scratch, symmetric);
                vectors = true,
            )
            @test values ≈ expected
            @test symmetric * vectors ≈ vectors * Diagonal(values)
            values, _ = Loraine.LRO.eigen!(ws, copyto!(scratch, symmetric))
            @test values ≈ expected
        end
        copyto!(scratch, symmetric)
        @test eigen_allocations(ws, scratch) == 0
        scratch[1, 1] = T(NaN)
        @test_throws ArgumentError Loraine.LRO.eigen!(ws, scratch)
    end
end

@testset "Eigen workspace with generic arithmetic" begin
    A = Float64x2[2 1; 1 2]
    ws = Loraine.LRO.EigenWorkspace(similar(A))
    @test isnothing(ws.lapack)
    values, vectors = Loraine.LRO.eigen!(ws, copy(A); vectors = true)
    @test values ≈ Float64x2[1, 3]
    @test A * vectors ≈ vectors * Diagonal(values)
    @test Loraine.LRO.eigmin!(ws, A) ≈ Float64x2(1)
    @test A == Float64x2[2 1; 1 2]
end

@testset "Buffered convergence preserves the iterate and errors" begin
    LS = Loraine.Solvers
    solver, _ = singular_schur_solver()
    solver.verb = 0
    i = LS.LRO.MatrixIndex(1)
    solver.X[i] .= Diagonal([-2.0, 3.0])
    solver.S[i] .= Diagonal([-5.0, 1.0])
    fill!(solver.Rd, 0.0)
    X, S = copy(solver.X[i]), copy(solver.S[i])
    expected = LS.LRO.errors(
        solver.model,
        solver.X;
        y = solver.y,
        primal_err = solver.Rp,
        dual_slack = solver.S,
        dual_err = solver.Rd,
    )
    LS.check_convergence(solver)
    @test all(isapprox.(solver.err, expected))
    @test solver.eigen_workspaces[i.value].scratch === solver.kron_tmp[i.value]
    @test solver.X[i] == X
    @test solver.S[i] == S
    @test LS.LRO.eigmin!(solver.eigen_workspaces[i.value], solver.X[i]) ≈ -2
    @test cone_allocations(solver.eigen_workspaces[i.value], solver.X[i]) == 0
end

# min -x₁ - x₂ over the disk of radius 1 and `scale * (1 - 2x₁) >= 0` times a
# 2x2 matrix, so the coefficients of the second block are large.
function badly_scaled_model(T, scale)
    LRO = Loraine.LRO
    disk = [T[1 0; 0 1], T[-1 0; 0 1], T[0 -1; -1 0]]
    half = [scale * T[1 0; 0 1], scale * T[2 0; 0 2], zeros(T, 2, 2)]
    C = [sparse(disk[1]), sparse(half[1])]
    A = [sparse(M[j]) for M in (disk, half), j in 2:3]
    return LRO.Model(
        C,
        A,
        T[1, 1],
        spzeros(T, 0),
        spzeros(T, 2, 0),
        [2, 2];
        objective_constant = T(3),
    )
end

@testset "Scaling of the matrices" begin
    LS = Loraine.Solvers
    LRO = Loraine.LRO
    @testset "Factors" begin
        # The matrices share the variables so only the matrices are scaled
        scaling = LS.Scaling(badly_scaled_model(Float64, 100.0))
        @test scaling.blocks ≈ [1, 1 / 200]
        @test scaling.variables == ones(2)
        # Each matrix has its variable, with coefficients 1 and 50 in the
        # linear constraint
        one_by_one(value) = sparse([1], [1], [value], 1, 1)
        model = LRO.Model(
            [one_by_one(1.0), one_by_one(1.0)],
            [one_by_one(i == j ? -1.0 : 0.0) for i in 1:2, j in 1:2],
            [-1.0, -1.0],
            sparsevec([-1.0]),
            sparse([-1.0; -50.0;;]),
            [1, 1],
        )
        scaling = LS.Scaling(model)
        @test scaling.blocks ≈ [1, 50]
        @test scaling.variables ≈ [1, 1 / 50]
        scaled = LS.scale(model, scaling)
        @test typeof(scaled) == typeof(model)
        @test -scaled.jacobian ≈ [-1 -1; -1 0; 0 -1]
        @test scaled.constant ≈ [-1, 1, 50]
        # The original problem is not modified
        @test model.C_lin == sparse([-1.0; -50.0;;])
    end
    @testset "Low-rank coefficients" begin
        factor = [1.0, 2.0]
        for A in (
            LRO.Factorization(factor, 3.0),
            LRO.Factorization(reshape(factor, 2, 1), [3.0]),
        )
            scaled = LS._scale(A, 2.0)
            @test typeof(scaled) == typeof(A)
            @test scaled ≈ 6 * factor * factor'
            @test A ≈ 3 * factor * factor'
        end
    end
    @testset "Solution $T kit=$kit" for T in (Float64, Float64x2), kit in 0:1
        model = badly_scaled_model(T, T(100))
        solver = LS.Solver{T}(model; kit, verb = 0, scaling = 1)
        LS.SolverCore.solve!(solver, model)
        stats = solver.stats
        @test stats.status == :first_order
        @test stats.solution ≈ [1 / 2, sqrt(3) / 2] rtol = 1e-5
        @test stats.objective ≈ 3 - (1 + sqrt(3)) / 2 rtol = 1e-6
        # The conditions of the original problem, not only of the scaled one
        x, X = stats.solution, stats.multipliers
        NLP = LS.NLPModels
        @test norm(NLP.grad(model, x) + NLP.jtprod(model, x, X)) < 1e-5
        @test abs(dot(NLP.cons(model, x), X)) < 1e-5
        if T == Float64
            errors = LRO.errors(model, x; multipliers = X)
            @test maximum(abs, errors) < 1e-5
        end
    end
    @testset "Option" begin
        # LowRankOpt only passes the option when solving
        model = Loraine.loraine(THETA1, Dict("verb" => 0, "scaling" => 1))
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(model, MOI.ObjectiveValue()) ≈ 23 rtol = 1e-6
        @test MOI.get(model, MOI.DualObjectiveValue()) ≈ 23 rtol = 1e-6
        solver = model.model.optimizer.solver
        @test solver.scaling isa LS.Scaling
        scaled = solver.solver
        MOI.optimize!(model)
        @test solver.solver === scaled
        MOI.set(model, MOI.RawOptimizerAttribute("scaling"), 0)
        MOI.optimize!(model)
        @test isnothing(solver.scaling)
        @test LRO.primal_model(solver.solver.model) === solver.model
        @test MOI.get(model, MOI.ObjectiveValue()) ≈ 23 rtol = 1e-6
        MOI.set(model, MOI.RawOptimizerAttribute("scaling"), 2)
        @test_throws ArgumentError MOI.optimize!(model)
    end
    @testset "No matrix" begin
        model = LRO.Model(
            SparseMatrixCSC{Float64,Int}[],
            Matrix{SparseMatrixCSC{Float64,Int}}(undef, 0, 1),
            [-1.0],
            sparsevec([-1.0]),
            sparse([-1.0;;]),
            Int[],
        )
        solver = LS.Solver{Float64}(model; verb = 0, scaling = 1)
        LS.SolverCore.solve!(solver, model)
        @test solver.stats.solution ≈ [1] rtol = 1e-5
    end
end
