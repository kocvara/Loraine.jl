module TestCGWorkspace
using Test, LinearAlgebra, SparseArrays, Random
import Loraine
import JuMP
const LRO = Loraine.Solvers.LRO
function check_application(op, P, x)
    out = similar(x)
    op(out, x)
    @test out ≈ P \ x
    if eltype(x) == Float64
        # Mixed sparse/dense buffers currently box MatrixIndex during dispatch.
        # Bound that fixed overhead while forbidding matrix/vector temporaries.
        allowance = isconcretetype(eltype(op.model.jprod_buffer)) ? 0 : 128
        @test (@allocated op(out, x)) <= allowance
    end
    for rhs in (-x, zero(x), 2x, x)
        op(out, rhs)
        @test out ≈ P \ rhs
    end
end
function check_workspace(::Type{T}, dims, rank) where {T}
    rng = MersenneTwister(17)
    n = 3
    A = [sparse([mod1(j, d)], [mod1(j, d)], T[j], d, d) for d in dims, j in 1:n]
    model = LRO.DualModel(
        [spzeros(T, d, d) for d in dims],
        A,
        zeros(T, n),
        SparseVector{T,Int64}(spzeros(T, 0)),
        SparseMatrixCSC{T,Int64}(spzeros(T, n, 0)),
        Int64.(dims),
    )
    model = LRO.ModelWorkspace(LRO.primal_model(model))
    U = [randn(rng, T, d, rank) / 10 for d in dims]
    Z = [Matrix{T}(I, d, d) + ones(T, d, d) / d for d in dims]
    workspace = nothing
    for zero_block in (false, true)
        zero_block && fill!(U[2], zero(T))
        D = Diagonal(T[2, 3, 4] .* (zero_block ? 2 : 1))
        V = hcat(
            [
                Matrix(model.coefficient_buffer[i])' * kron(U[i], Z[i]) for
                i in eachindex(dims)
            ]...,
        )
        P = D + V * V'
        S = cholesky(Symmetric(I + V' * (D \ V)))
        op = Loraine.Solvers.MyM(model, factorize(D), U, Z, S, workspace)
        if !isnothing(workspace)
            @test op === workspace
            @test op.AAAAinvx === workspace.AAAAinvx
            @test op.AyU === workspace.AyU
            @test op.yy === workspace.yy
            @test op.y33 === workspace.y33
        end
        workspace = op
        check_application(op, P, randn(rng, T, n))
    end
end
function check_rank_one_preparation(dims)
    rng = MersenneTwister(23)
    nvar = 3
    A = [
        sparse([mod1(j, d)], [mod1(j, d)], [Float64(j)], d, d) for
        d in dims, j in 1:nvar
    ]
    model = LRO.DualModel(
        [spzeros(d, d) for d in dims],
        A,
        zeros(nvar),
        SparseVector{Float64,Int64}(spzeros(0)),
        SparseMatrixCSC{Float64,Int64}(spzeros(nvar, 0)),
        Int64.(dims),
    )
    solver, halpha = Loraine.Solvers.load(model, Dict("verb" => 0))
    solver.to = Loraine.Solvers.TimerOutput()
    # Match the Int64 Jacobian indices seen in the 32-bit CI failure.
    @test all(
        J -> eltype(rowvals(J)) == Int64,
        solver.workspace.coefficient_buffer,
    )
    matrices = [Matrix{Float64}(I, d, d) for d in dims]
    solver.W = LRO.ShapedConeVector(
        Float64[],
        [Loraine.Solvers.FactoredMatrix(M, M, M) for M in matrices],
    )
    halpha.Umat = [randn(rng, d, 1) for d in dims]
    halpha.Z = [randn(rng, d, d) for d in dims]
    D = spdiagm([2.0, 3.0, 4.0])
    V = hcat(
        [
            Matrix(solver.workspace.coefficient_buffer[i])' *
            kron(halpha.Umat[i], halpha.Z[i]) for i in eachindex(dims)
        ]...,
    )
    S = Loraine.Solvers.prec_alpha_S!(solver, halpha, diag(D))
    @test S ≈ V' * Matrix(D)^2 * V
end
function preparation_allocations(solver, halpha)
    @allocated Loraine.Solvers.Prec_for_CG_tilS_prep(solver, halpha)
end

@testset "Rank-one preconditioner preparation" begin
    for dims in ([3], [3, 4, 1])
        check_rank_one_preparation(dims)
    end
end

function rank_one_allocations(t, block, U, Z, weights)
    @allocated Loraine.Solvers.rank_one_product!(t, block, U, Z, weights)
end

@testset "Rank-one sparse contraction reuses its pattern" begin
    rng = MersenneTwister(31)
    for T in (Float32, Float64), n in (1, 3, 20), empty in (false, true)
        nvar = 4
        A = [
            sparse(
                mod1.([1, 1, 3, 3], n),
                mod1.([1, 3, 1, 3], n),
                T[j, -j, 2j, j],
                n,
                n,
            ) for _ in 1:1, j in 1:nvar
        ]
        fill!(nonzeros(A[1, end]), zero(T))
        empty && foreach(a -> fill!(nonzeros(a), zero(T)), A)
        empty && foreach(dropzeros!, A)
        original = deepcopy(A)
        model = LRO.DualModel(
            [spzeros(T, n, n)],
            A,
            zeros(T, nvar),
            SparseVector{T,Int64}(spzeros(T, 0)),
            SparseMatrixCSC{T,Int64}(spzeros(T, nvar, 0)),
            Int64[n],
        )
        buffered = LRO.ModelWorkspace(LRO.primal_model(model))
        block = Loraine.Solvers.RankOneBlock(buffered, LRO.MatrixIndex(1))
        @test eltype(rowvals(block.AU)) == Int
        @test eltype(rowvals(block.contraction)) == Int
        rows, columns = copy(rowvals(block.AU)), copy(block.AU.colptr)
        storage = nonzeros(block.AU)
        contraction = copy(block.contraction)
        for pass in 1:3
            U = pass == 1 ? ones(T, n, 1) : randn(rng, T, n, 1)
            Z = randn(rng, T, n, n)
            weights = pass == 2 ? zeros(T, nvar) : T[1, 2, 3, 4]
            expected =
                -Diagonal(weights) *
                Matrix(buffered.coefficient_buffer[1])' *
                kron(U, Z)
            t = zeros(T, nvar, n)
            @test Loraine.Solvers.rank_one_product!(t, block, U, Z, weights) ===
                  t
            @test t ≈ expected
            @test rank_one_allocations(t, block, U, Z, weights) == 0
            @test nonzeros(block.AU) === storage
            @test rowvals(block.AU) == rows
            @test block.AU.colptr == columns
            @test block.contraction == contraction
            @test all(
                j -> LRO.jac(model, j, LRO.MatrixIndex(1)) == original[1, j],
                1:nvar,
            )
        end
    end
end

@testset "CG preconditioner workspace" begin
    for T in (Float32, Float64),
        dims in ([3, 4, 1], [20, 40, 1]),
        rank in (1, 2)

        @testset "$T dims=$dims rank=$rank" begin
            check_workspace(T, dims, rank)
        end
    end
end
function scaling_allocations(U, Z, ws, W, aamat)
    @allocated Loraine.Solvers.cg_scaling!(U, Z, ws, W, aamat)
end

@testset "CG scaling reuses buffers and matches spectral reconstruction" begin
    rng = MersenneTwister(29)
    for T in (Float32, Float64), n in (1, 3, 7), k in unique((1, min(2, n), n))
        Q = Matrix(qr(randn(rng, n, n)).Q)
        U, Z = zeros(T, n, k), zeros(T, n, n)
        ws = LRO.EigenWorkspace(zeros(T, n, n))
        for aamat in (0, 1), shift in (0.0, 0.5)
            # Also cover ill-conditioned scalings seen near convergence.
            spectrum = if n > 1 && shift == 0.5
                exp10.(range(0.0, T == Float32 ? 4.0 : 12.0; length = n))
            else
                (1:n) .+ shift
            end
            W = T.(Q * Diagonal(spectrum) * Q')
            original = copy(W)
            # Reference the previous implementation, which reconstructed W0.
            F = eigen(Float64.(W))
            small = F.values[1:(n-k)]
            tau = if isempty(small)
                minimum(F.values)
            elseif aamat == 0
                minimum(small)
            else
                (minimum(small) + sum(small) / length(small)) / 2 - 1e-14
            end
            Uref =
                F.vectors[:, (n-k+1):n] *
                Diagonal(sqrt.(F.values[(n-k+1):n] .- tau))
            W0 = F.vectors * Diagonal(vcat(small, fill(tau, k))) * F.vectors'
            expected = 2W0 + Uref * Uref'
            actual_tau = Loraine.Solvers.cg_scaling!(U, Z, ws, W, aamat)
            @test actual_tau ≈ tau atol = 20eps(T) * norm(W)
            @test U * U' ≈ T.(Uref * Uref') atol = 20eps(T) * norm(W)
            @test Z * Z' ≈ T.(expected)
            @test istril(Z)
            @test all(>(0), diag(Z))
            @test W == original
            @test scaling_allocations(U, Z, ws, W, aamat) == 0
        end
    end
end

@testset "Preconditioner assembly reuses setup storage" begin
    LS = Loraine.Solvers
    for T in (Float64, Float32),
        rank in (1, 2),
        scalars in (:none, :bounds, :general)

        dims = [3, 4]
        nvar = 3
        C_lin = if scalars == :none
            SparseMatrixCSC{T,Int64}(spzeros(T, nvar, 0))
        elseif scalars == :bounds
            sparse(Int64[1, 3], Int64[1, 2], T[1, 2], nvar, 2)
        else
            sparse(Int64[1, 2, 2, 3], Int64[1, 1, 2, 2], T[1, 2, 1, 3], nvar, 2)
        end
        A = [
            sparse([mod1(j, d)], [mod1(j, d)], [T(j)], d, d) for
            d in dims, j in 1:nvar
        ]
        model = LRO.DualModel(
            [spdiagm(ones(T, d)) for d in dims],
            A,
            zeros(T, nvar),
            SparseVector{T,Int64}(sparsevec(ones(T, size(C_lin, 2)))),
            C_lin,
            Int64.(dims),
        )
        state = LS.Solver{T}(model; kit = 1, erank = rank, verb = 0)
        solver, halpha = state.solver, state.halpha
        solver.kit = 1
        solver.erank = rank
        solver.to = LS.TimerOutput()
        LS.setup_solver(solver, halpha)
        LS.initial_point(solver)
        for idx in LRO.matrix_indices(solver.model)
            d = dims[idx.value]
            solver.X[idx] .= Diagonal(collect(1.0:d))
            solver.S[idx] .= Diagonal(collect(2.0:(d+1)))
        end
        LS.prepare_W(solver)
        solver.y_buffer .= 1:nvar
        rhs = copy(solver.y_buffer)
        buffers = halpha.cg_assembly
        @test (@inferred LS.cg_assembly!(
            halpha,
            T,
            nvar,
            sum(length, halpha.Umat),
        )) === buffers
        rank_one_blocks = halpha.cg_rank_one
        U, Z = copy(halpha.Umat), copy(halpha.Z)
        base = nothing
        for pass in 1:2
            LS.Prec_for_CG_tilS_prep(solver, halpha)
            # `AAAATtau` is `C_lin * Diagonal(X_lin ./ S_lin) * C_lin'` up to
            # a multiple of the identity
            X_lin = solver.X[LRO.ScalarIndex]
            expected_base = C_lin * Diagonal(X_lin .* solver.S_lin_inv) * C_lin'
            if scalars == :general
                if T == Float64
                    @test halpha.AAAATtau isa SparseMatrixCSC{T,Int}
                    @test halpha.AAAATtau_fact isa SparseArrays.CHOLMOD.Factor
                    @test Matrix(sparse(halpha.AAAATtau_fact)) ≈ halpha.AAAATtau
                else
                    # CHOLMOD only supports `Float64`
                    @test halpha.AAAATtau isa Matrix{T}
                    @test halpha.AAAATtau_fact isa Cholesky
                    @test Matrix(halpha.AAAATtau_fact) ≈ halpha.AAAATtau
                end
                @test !isdiag(halpha.AAAATtau)
                @test halpha.AAAATtau - expected_base ≈
                      (halpha.AAAATtau[1, 1] - expected_base[1, 1]) * I
                if pass == 1
                    base = (halpha.AAAATtau, halpha.AAAATtau_fact)
                else
                    @test halpha.AAAATtau === base[1]
                    @test halpha.AAAATtau_fact === base[2]
                end
            else
                @test isnothing(halpha.AAAATtau)
                @test halpha.AAAATtau_fact isa Diagonal
                D = halpha.AAAATtau_fact
                @test Matrix(D) - expected_base ≈
                      (D[1, 1] - expected_base[1, 1]) * I
            end
            V = hcat(
                [
                    Matrix(solver.workspace.coefficient_buffer[i])' *
                    kron(halpha.Umat[i], halpha.Z[i]) for
                    i in eachindex(dims)
                ]...,
            )
            expected = I + V' * (halpha.AAAATtau_fact \ V)
            @test solver.y_buffer == rhs
            if T == Float64 && rank == 1
                if scalars == :general
                    # SparseArrays refactorization still allocates, including
                    # CSC-to-CHOLMOD conversion and shift storage. Keep the
                    # target visible while investigating an upstream fix.
                    @test_broken preparation_allocations(solver, halpha) == 0
                else
                    @test preparation_allocations(solver, halpha) == 0
                end
            end
            @test all(a === b for (a, b) in zip(U, halpha.Umat))
            @test all(a === b for (a, b) in zip(Z, halpha.Z))
            @test halpha.cg_rank_one === rank_one_blocks
            @test Matrix(halpha.cholS) ≈ expected
            @test all(a === b for (a, b) in zip(buffers, halpha.cg_assembly))
            @test halpha.cholS.factors === buffers[2]
            application =
                @inferred LS.make_preconditioner(halpha, solver.workspace)
            @test application === halpha.cg_preconditioner
            @test application.AAAATtau_fact === halpha.AAAATtau_fact
            @test application.cholS === halpha.cholS
            @test application.AAAAinvx === halpha.cg_preconditioner.AAAAinvx
        end
        # Typed state must still support changing preconditioner modes and
        # rebuilding their setup buffers on the same solver instance.
        for mode in (0, 2, 4, 1)
            solver.preconditioner = mode
            solver.aamat = mode == 2 ? 0 : 1
            solver.verb = 0
            LS.setup_solver(solver, halpha)
            LS.initial_point(solver)
            LS.myIPstep(solver, halpha)
            LS.check_convergence(solver)
            if mode in (2, 4)
                @test halpha.AAAATtau_diag isa Vector{T}
            end
            @test all(isfinite, solver.err)
            @test all(isfinite, solver.dely)
            if mode == 4
                # The solve loop can switch to mode 1 without another setup.
                solver.preconditioner = 1
                LS.prepare_W(solver)
                LS.Prec_for_CG_tilS_prep(solver, halpha)
                @test isnothing(halpha.AAAATtau) == (scalars != :general)
                if scalars == :general
                    base_factor = halpha.AAAATtau_fact
                    if base_factor isa SparseArrays.CHOLMOD.Factor
                        base_factor = sparse(base_factor)
                    end
                    @test Matrix(base_factor) ≈ Matrix(halpha.AAAATtau)
                end
            end
        end
    end
end

function factor_allocations(halpha, S)
    @allocated Loraine.Solvers.factor_preconditioner!(halpha, S)
end

@testset "Preconditioner factor wrapper follows its buffer" begin
    LS = Loraine.Solvers
    for T in (Float32, Float64)
        model = LRO.DualModel(
            [spdiagm(T[1, 1])],
            reshape([spzeros(T, 2, 2)], 1, 1),
            zeros(T, 1),
            SparseVector{T,Int64}(spzeros(T, 0)),
            SparseMatrixCSC{T,Int64}(spzeros(T, 1, 0)),
            Int64[2],
        )
        halpha = LS.Solver{T}(model).halpha
        original = T[4 1; 1 3]
        S = copy(original)
        LS.factor_preconditioner!(halpha, S)
        factor = halpha.cholS
        @test factor.factors === S
        @test Matrix(factor) ≈ original
        copyto!(S, original)
        factor_allocations(halpha, S)
        copyto!(S, original)
        @test factor_allocations(halpha, S) == 0
        @test halpha.cholS === factor
        @test Matrix(factor) ≈ original

        S = Matrix(Diagonal(T[2, 3, 4]))
        LS.factor_preconditioner!(halpha, S)
        @test halpha.cholS.factors === S
        @test Matrix(halpha.cholS) ≈ Matrix(Diagonal(T[2, 3, 4]))
        factor = halpha.cholS
        @test_throws PosDefException LS.factor_preconditioner!(
            halpha,
            -Matrix{T}(I, 2, 2),
        )
        @test halpha.cholS === factor
    end
end

function cg_iteration_allocations(solver, halpha)
    return @allocated begin
        Loraine.Solvers.myIPstep(solver, halpha)
        solver.tol_cg = max(solver.tol_cg * solver.tol_cg_up, solver.tol_cg_min)
        Loraine.Solvers.check_convergence(solver)
        nothing
    end
end

@testset "Mixed PSD/scalar CG iterations reuse diagonal storage" begin
    LS = Loraine.Solvers
    model = JuMP.Model(Loraine.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_attribute(model, "kit", 1)
    JuMP.@variable(model, y[1:3])
    JuMP.@variable(model, z >= 1)
    JuMP.@constraint(
        model,
        [y[1] -1 -1; -1 y[2] -1; -1 -1 y[3]] in JuMP.PSDCone()
    )
    JuMP.@objective(model, Min, sum(y) + z)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == JuMP.MOI.OPTIMAL
    @test JuMP.objective_value(model) ≈ 7 atol = 1e-6
    state = JuMP.unsafe_backend(model).solver
    solver, halpha = state.solver, state.halpha
    solver.to = LS.TimerOutput()
    LS.setup_solver(solver, halpha)
    LS.initial_point(solver)
    @test solver.kit == 1
    base, factor = halpha.AAAATtau, halpha.AAAATtau_fact
    @test isnothing(base)
    @test factor isa Diagonal
    storage = factor.diag
    for _ in 1:2
        cg_iteration_allocations(solver, halpha)
    end
    @test cg_iteration_allocations(solver, halpha) == 0
    @test halpha.AAAATtau === base
    @test halpha.AAAATtau_fact === factor
    @test factor.diag === storage
end

@testset "CG iteration reuses its preconditioner without allocations" begin
    LS = Loraine.Solvers
    path = joinpath(dirname(@__DIR__), "examples", "data", "theta1.dat-s")
    model = Loraine.loraine(
        path,
        Dict("verb" => 0, "kit" => 1, "initpoint" => 1, "eDIMACS" => 1e-6),
    )
    @test JuMP.MOI.get(model, JuMP.MOI.TerminationStatus()) == JuMP.MOI.OPTIMAL
    state = JuMP.unsafe_backend(model).solver
    solver, halpha = state.solver, state.halpha
    solver.to = LS.TimerOutput()
    LS.setup_solver(solver, halpha)
    LS.initial_point(solver)
    solver.tol_cg = 1e-2
    for _ in 1:2
        cg_iteration_allocations(solver, halpha)
    end
    application, factor = halpha.cg_preconditioner, halpha.cholS
    for _ in 1:2
        @test cg_iteration_allocations(solver, halpha) == 0
        @test halpha.cg_preconditioner === application
        @test halpha.cholS === factor
        @test all(isfinite, solver.err)
    end
end

function two_block_solver(
    T;
    scalars = (Int64[1, 3], Int64[1, 2], T[1, 2]),
    kws...,
)
    rng = MersenneTwister(31)
    dims, nvar = [5, 3], 4
    A = [
        SparseMatrixCSC{T,Int64}(sparse(Symmetric(randn(rng, T, d, d)))) for
        d in dims, _ in 1:nvar
    ]
    model = LRO.DualModel(
        [SparseMatrixCSC{T,Int64}(spdiagm(ones(T, d))) for d in dims],
        A,
        ones(T, nvar),
        SparseVector{T,Int64}(sparsevec(ones(T, 2))),
        sparse(scalars..., nvar, 2),
        Int64.(dims),
    )
    state = Loraine.Solvers.Solver{T}(
        model;
        kit = 1,
        verb = 0,
        initpoint = 1,
        kws...,
    )
    solver, halpha = state.solver, state.halpha
    solver.to = Loraine.Solvers.TimerOutput()
    Loraine.Solvers.setup_solver(solver, halpha)
    Loraine.Solvers.initial_point(solver)
    return solver, halpha
end

# Scaling matrices whose eigenvalues are the square roots of `spectra`.
function set_scaling!(solver, spectra)
    for (idx, spectrum) in zip(LRO.matrix_indices(solver.model), spectra)
        solver.X[idx] .= Diagonal(spectrum)
        solver.S[idx] .= Matrix(I, length(spectrum), length(spectrum))
    end
    return Loraine.Solvers.prepare_W(solver)
end

function check_block_ranks(solver, halpha, ranks)
    LS = Loraine.Solvers
    LS.Prec_for_CG_tilS_prep(solver, halpha)
    @test size.(halpha.Umat, 2) == ranks
    P = Matrix(halpha.AAAATtau_fact)
    for i in eachindex(ranks)
        V =
            Matrix(solver.workspace.coefficient_buffer[i])' *
            kron(halpha.Umat[i], halpha.Z[i])
        P += V * V'
    end
    op = LS.make_preconditioner(halpha, solver.workspace)
    @test op === halpha.cg_preconditioner
    check_application(op, P, eltype(P)[1, -2, 3, 1])
    return
end

@testset "Preconditioner with one rank per matrix" begin
    spectra = ([1, 2, 3, 100, 400], [1, 2, 100])
    for T in (Float64, Float32),
        (erank, ranks) in (
            (2, [2, 2]),
            (3, [3, 3]),
            ([1, 1], [1, 1]),
            ([2, 0], [2, 0]),
            ([0, 1], [0, 1]),
            ([0, 0], [0, 0]),
            ([1, 9], [1, 3]),
        )

        @testset "$T erank=$erank" begin
            solver, halpha = two_block_solver(T; erank)
            @test solver.kit == 1
            set_scaling!(solver, spectra)
            check_block_ranks(solver, halpha, ranks)
        end
    end
    @test_throws DimensionMismatch two_block_solver(Float64; erank = [1, 2, 3])
    @test two_block_solver(Float64; erank = [4, 2])[1].kit == 0
    @test two_block_solver(Float64; erank = [4, 1])[1].kit == 1
end

@testset "Rank chosen from the scaling matrices" begin
    for T in (Float64, Float32)
        solver, halpha = two_block_solver(T; erank = 9, erank_tol = 5.0)
        @test solver.kit == 1
        # The ranks go up and down so that all the buffers are resized.
        for (spectra, ranks) in (
            (([1, 2, 3, 100, 400], [1, 2, 100]), [2, 1]),
            (([1, 2, 3, 4, 400], [1, 2, 100]), [1, 1]),
            (([1, 2, 3, 4, 5], [1, 2, 3]), [0, 0]),
            (([1, 100, 100, 100, 100], [1, 2, 3]), [4, 0]),
        )
            set_scaling!(solver, spectra)
            check_block_ranks(solver, halpha, ranks)
        end
    end
    solver, halpha = two_block_solver(Float64; erank = [1, 0], erank_tol = 5.0)
    set_scaling!(solver, ([1, 2, 3, 100, 400], [1, 2, 100]))
    check_block_ranks(solver, halpha, [1, 0])
    @test Loraine.Solvers.numerical_rank([-1e-20, 1.0, 1.0], 100.0, 3) == 2
end

@testset "Diagonal that replaces the small eigenvalues" begin
    for T in (Float64, Float32)
        solver, halpha = two_block_solver(T; erank = [0, 0])
        @test solver.aamat == 2
        # The scaling matrices are 2I and 3I.
        set_scaling!(solver, (fill(4, 5), fill(9, 3)))
        Loraine.Solvers.Prec_for_CG_tilS_prep(solver, halpha)
        @test halpha.baseline ≈ fill(T(13), 4)
        # It is exact if the columns of the Jacobian are orthogonal.
        solver.aamat = 1
        Loraine.Solvers.Prec_for_CG_tilS_prep(solver, halpha)
        J1, J2 = solver.workspace.coefficient_buffer
        AtA(J) = diag(Matrix(J)' * Matrix(J))
        @test halpha.baseline ≈ 4 * AtA(J1) + 9 * AtA(J2)
    end
end

@testset "Regularized Cholesky of the sparse part" begin
    LS = Loraine.Solvers
    # Numerically singular, with a diagonal of very different magnitudes.
    H = [1e-10 0 0; 0 1e10 1e10; 0 1e10 1e10*(1-1e-15)]
    for storage in (Matrix, sparse)
        @test !issuccess(LS._cholesky!(nothing, storage(H)))
        F = LS._regularized_cholesky!(nothing, storage(H))
        @test issuccess(F)
        # The small entry is kept.
        @test (F\[1.0, 0, 0])[1] ≈ 1e10 rtol = 1e-6
        # The factor can be reused for a matrix with the same pattern.
        G = [1.0 0 0; 0 2 1; 0 1 2]
        @test LS._regularized_cholesky!(F, storage(G)) \ ones(3) ≈ G \ ones(3)
        @test_throws PosDefException LS._regularized_cholesky!(
            nothing,
            storage(-G),
        )
    end
end

@testset "Preconditioner with coupled scalar constraints" begin
    LS = Loraine.Solvers
    for T in (Float64, Float32), erank in (1, 2, [2, 0])
        # The first scalar constraint involves two variables.
        scalars = (Int64[1, 2, 3], Int64[1, 1, 2], T[10, -10, 2])
        solver, halpha = two_block_solver(T; scalars, erank)
        set_scaling!(solver, ([1, 2, 3, 100, 400], [1, 2, 100]))
        LS.Prec_for_CG_tilS_prep(solver, halpha)
        @test !LS.has_rank_one_formula(halpha)
        P = Matrix(halpha.AAAATtau)
        @test !isdiag(P)
        for i in 1:2
            V =
                Matrix(solver.workspace.coefficient_buffer[i])' *
                kron(halpha.Umat[i], halpha.Z[i])
            P += V * V'
        end
        op = LS.make_preconditioner(halpha, solver.workspace)
        for x in eachcol(Matrix{T}(I, 4, 4))
            @test op(zeros(T, 4), Vector(x)) ≈ P \ x
        end
    end
end

@testset "Sparse solve and product for the preconditioner" begin
    LS = Loraine.Solvers
    rng = MersenneTwister(5)
    for n in (1, 10, 60), density in (0.02, 0.3), k in (0, 1, 25)
        C = sprandn(rng, n, n, density)
        H = C * C' + I
        # Rows that are empty, sparse and dense
        B = sprandn(rng, n, k, 0.05)
        n > 1 && k > 0 && (B[2, :] .= 1)
        expected = Matrix(B)' * (Matrix(H) \ Matrix(B))
        S = fill(NaN, k, k)
        for F in (cholesky(Hermitian(H)), cholesky(Hermitian(Matrix(H))))
            @test LS.gram_solve!(S, F, B) ≈ expected
        end
        D = Diagonal(rand(rng, n) .+ 1)
        @test LS.gram_solve!(S, D, B) ≈ Matrix(B)' * (D \ Matrix(B))
        @test issymmetric(S)
    end
end

@testset "Corrections of an ill-conditioned preconditioner" begin
    LS = Loraine.Solvers
    n = 6
    entries = [(i, j) for j in 1:3 for i in 1:j]
    A = [
        sparse(unique([i, j]), unique([j, i]), ones(i == j ? 1 : 2), 3, 3)
        for _ in 1:1, (i, j) in entries
    ]
    model = LRO.ModelWorkspace(
        LRO.primal_model(
            LRO.DualModel(
                [spzeros(3, 3)],
                A,
                zeros(n),
                SparseVector{Float64,Int64}(spzeros(0)),
                SparseMatrixCSC{Float64,Int64}(spzeros(n, 0)),
                Int64[3],
            ),
        ),
    )
    U, Z = [reshape([1.0, 2.0, 3.0], 3, 1)], [[1.0 0 0; 2 1 0; 1 3 2]]
    V = Matrix(model.coefficient_buffer[1])' * kron(U[1], Z[1])
    function relative_error(d, corrections)
        D = Diagonal(d)
        S = cholesky(Symmetric(I + V' * (D \ V)))
        op = LS.MyM(model, D, U, Z, S)
        x = V * (V' * ones(n))
        LS.set_corrections!(op, ones(n), zeros(n))
        chosen = op.corrections
        corrections || (op.corrections = 0)
        exact = Float64.((big.(Matrix(D)) + big.(V) * big.(V)') \ big.(x))
        return norm(op(zeros(n), x) - exact) / norm(exact), chosen
    end
    # Nothing to correct
    error, chosen = relative_error(ones(n), true)
    @test chosen == 0
    @test error < 1e-10
    # The entries of `D` have very different magnitudes.
    d = [1e-11, 1e-3, 1e-9, 1e-5, 1e-10, 1e-7]
    error, chosen = relative_error(d, true)
    @test 1 <= chosen <= LS.MAX_CORRECTIONS
    @test error < 1e-6
    @test relative_error(d, false)[1] > 100 * error
end

@testset "Solve with one rank per matrix" begin
    for options in (
            ["erank" => [1, 0]],
            ["erank" => [0, 1]],
            ["erank" => 3, "erank_tol" => 100.0],
        ),
        preconditioner in (1, 2, 4)

        model = JuMP.Model(Loraine.Optimizer)
        JuMP.set_silent(model)
        JuMP.set_attribute(model, "kit", 1)
        JuMP.set_attribute(model, "preconditioner", preconditioner)
        for (name, value) in options
            JuMP.set_attribute(model, name, value)
        end
        JuMP.@variable(model, y[1:3])
        JuMP.@variable(model, z[1:4])
        JuMP.@constraint(
            model,
            [y[1] -1 -1; -1 y[2] -1; -1 -1 y[3]] in JuMP.PSDCone()
        )
        JuMP.@constraint(
            model,
            [z[1] 1 1 1; 1 z[2] 1 1; 1 1 z[3] 1; 1 1 1 z[4]] in JuMP.PSDCone()
        )
        JuMP.@objective(model, Min, sum(y) + sum(z))
        JuMP.optimize!(model)
        @test JuMP.termination_status(model) == JuMP.MOI.OPTIMAL
        # The optimal value is 6 for the first matrix and 4 for the second.
        @test JuMP.objective_value(model) ≈ 10 atol = 1e-4
    end
end

end
