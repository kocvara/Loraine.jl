using ConjugateGradients
using GenericLinearAlgebra

# Fill `chol_work` with the identity and store its (trivial) Cholesky, so that
# `cholBBBB` stays a valid `Cholesky` even on the give-up path
# (status 3 or 5).
function set_identity_chol!(solver::MySolver)
    fill!(solver.chol_work, 0)
    view(solver.chol_work, diagind(solver.chol_work)) .= 1
    solver.cholBBBB = cholesky!(Hermitian(solver.chol_work))
    return
end

# If `S = C - A'y - Rd ⪰ 0`, every feasible `X` satisfies
# `b'y = ⟨A'y, X⟩ <= (norm(C) + norm(Rd)) * norm(X)`. So if this returns `true`,
# `norm(X) >= 1000 * norm(b)`: there is probably no feasible `X`, and `b'y` is
# unbounded along `y`. In addition, the two objective values have to differ, as
# they are close to each other near the solution of a bounded problem.
function is_unbounded_direction(solver::MySolver)
    model = solver.model
    dobj = LRO.dual_obj(model, solver.y)
    pobj = NLPModels.obj(model, solver.X)
    C_norm = norm(LRO.grad(model, LRO.ScalarIndex))
    for i in LRO.matrix_indices(model)
        C_norm = hypot(C_norm, norm(LRO.grad(model, i)))
    end
    violation = (C_norm + norm(solver.Rd)) * norm(LRO.cons_constant(model))
    return dobj > 0 && pobj < dobj / 2 && violation <= 1e-3 * dobj
end

# The linear system also becomes hard to solve for unbounded problems, so check
# whether the last iterate shows it before reporting a numerical failure. The
# callers do not take the step, so that this iterate is returned.
function give_up!(solver::MySolver, reason)
    solver.status = is_unbounded_direction(solver) ? 3 : 5
    if solver.verb > 0
        if solver.status == 3
            @warn("$reason, problem probably unbounded (stopping status = 3)")
        else
            @warn("$reason, giving up (stopping status = 5)")
        end
    end
    return
end

function give_up_schur!(solver::MySolver, reason)
    give_up!(solver, reason)
    set_identity_chol!(solver)
    return
end

# The CG residual becomes primal infeasibility, but `tol_cg` is relative to
# `norm(h)`, which grows as the iterates approach the boundary of the cone. The
# residual only needs to be small compared to the current DIMACS error, so it is
# not reduced to the level of `eDIMACS` before the last iterations.
function cg_tolerance(solver::MySolver{T}, h) where {T}
    # `solver.err` is not available before the end of the first iteration
    solver.iter <= 1 && return solver.tol_cg
    b = LRO.cons_constant(solver.model)
    error = max(solver.eDIMACS, T(sum(abs, solver.err)) / 100)
    target = error * (1 + norm(b)) / 10
    return min(solver.tol_cg, max(target / norm(h), 4 * eps(T)))
end

function solve_cg(solver, A, h, M)
    # ConjugateGradients requires these keyword types on both architectures.
    tol = Float64(cg_tolerance(solver, h))
    max_iter = Int64(10000)
    direction = solver.dely
    set_corrections!(M, h, direction)
    fill!(direction, 0)
    exit_code, num_iters = cg!(
        A,
        h,
        direction;
        tol,
        maxIter = max_iter,
        precon = M,
        data = solver.cg_data,
    )
    if exit_code < 0
        # The SMW preconditioner can lose positivity through cancellation.
        # Retry the original system instead of using a failed CG direction.
        if solver.verb > 0
            println(
                "Preconditioned CG failed, retrying without preconditioning",
            )
        end
        fill!(direction, 0)
        exit_code, retry_iters = cg!(
            A,
            h,
            direction;
            tol,
            maxIter = max_iter,
            precon = MyM_no(solver.to),
            data = solver.cg_data,
        )
        num_iters += retry_iters
        if exit_code < 0
            give_up!(
                solver,
                "CG failed without preconditioning (exit code $exit_code)",
            )
        end
    end
    # CG's zero counts use native Int, but its loop counts use Int64.
    # Keep one return type on 32-bit Julia so this tuple stays unboxed.
    return direction, exit_code, Int64(num_iters)
end

function predictor(solver::MySolver{T}, halpha::Halpha) where {T}
    solver.predict = true
    # The native Jacobian adjoint of the free-variable model is the negated
    # cone-variable Jacobian, so this computes `Rp = b - A(X)`.
    LRO.jtprod!(solver.workspace, solver.X, solver.Rp)
    solver.Rp .+= LRO.cons_constant(solver.model)

    for mat_idx in LRO.matrix_indices(solver.model)
        solver.Rd[mat_idx] .=
            LRO.unsafe_cons(solver.workspace, solver.y, mat_idx)
    end

    if LRO.num_scalars(solver.model) > 0
        LRO.dual_cons!(
            solver.model,
            solver.y,
            solver.Rd[LRO.ScalarIndex],
            LRO.ScalarIndex,
        )
    end
    solver.Rd .-= solver.S

    if solver.kit == 0   # if direct solver; compute the Hessian matrix
        LRO.schur_complement!(solver.workspace, solver.W, solver.BBBB)
    end

    # RHS for the Hessian equation
    tmp = solver.sol_buffer
    if !isempty(tmp[LRO.ScalarIndex])
        tmp[LRO.ScalarIndex] .=
            solver.W[LRO.ScalarIndex] .* solver.Rd[LRO.ScalarIndex] .+
            solver.X[LRO.ScalarIndex]
    end
    for mat_idx in LRO.matrix_indices(solver.model)
        i = mat_idx.value
        # tmp[i] = W * (Rd[i] + S[i]) * W   (W is a FactoredMatrix, in place)
        RS = solver.kron_tmp[i]
        RS .= solver.Rd[mat_idx] .+ solver.S[mat_idx]
        mul!(solver.kron_tmp2[i], solver.W[mat_idx], RS)
        mul!(tmp[mat_idx], solver.kron_tmp2[i], solver.W[mat_idx])
    end
    h = solver.y_buffer
    LRO.jtprod!(solver.workspace, tmp, h)
    h .= solver.Rp .- h

    # solving the linear system()
    if solver.kit == 0   # direct solver
        BBBB = LinearAlgebra.Hermitian(solver.BBBB)
        #     @timeit solver.to "backslash" begin
        if parent(BBBB) isa SparseMatrixCSC
            # Convert to dense because
            # 1. Cholesky is not implemented for `MultiFloat` for sparse
            # 2. It causes issues like https://github.com/JuliaSparse/SparseArrays.jl/issues/630, although that issue could be fixed by densifying the vector `h`.
            BBBB = LinearAlgebra.Hermitian(
                Matrix(parent(BBBB)),
                LinearAlgebra.sym_uplo(BBBB.uplo),
            )
        end
        # Reuse storage instead of allocating a dense factor matrix each iteration.
        # `check = false` returns an unsuccessful factorization instead of
        # throwing, so we avoid building/catching a `PosDefException`.
        uplo = LinearAlgebra.sym_uplo(BBBB.uplo)
        copyto!(solver.chol_work, parent(BBBB))
        chol = cholesky!(Hermitian(solver.chol_work, uplo); check = false)
        if !issuccess(chol)
            if solver.verb > 0
                println("Matrix H not positive definite, trying to regularize")
            end
            icount = 0
            solver.regcount += 1
            if solver.regcount > 5
                give_up_schur!(solver, "too many regularizations of H")
                return
            end
            while true
                solver.BBBB .= solver.BBBB .+ 1e-4 .* I(size(solver.BBBB, 1))
                copyto!(solver.chol_work, solver.BBBB)
                chol =
                    cholesky!(Hermitian(solver.chol_work, uplo); check = false)
                issuccess(chol) && break
                icount += 1
                if icount > 1000
                    give_up_schur!(solver, "H cannot be made positive definite")
                    return
                end
            end
        end
        solver.cholBBBB = chol
        ldiv!(solver.dely, solver.cholBBBB, h)
    else
        A = MyA(solver.W, solver.workspace, solver.to)
        if solver.preconditioner == 0
            M = MyM_no(solver.to)
        elseif solver.preconditioner == 1
            # The factorizations fail if the scaling matrices are numerically
            # singular, e.g., for unbounded problems.
            try
                Prec_for_CG_tilS_prep(solver, halpha)
            catch err
                err isa PosDefException || rethrow()
                give_up!(solver, "the preconditioner cannot be factorized")
                return
            end
            M = make_preconditioner(halpha, solver.workspace)
            halpha.cg_preconditioner = M
        elseif solver.preconditioner == 2 || solver.preconditioner == 4
            Prec_for_CG_beta(solver, halpha)
            M = MyM_beta(solver.model, halpha.AAAATtau_diag)
        end

        # @timeit solver.to "CG predictor" begin
        solver.dely, exit_code, num_iters = solve_cg(solver, A, h, M)
        # end

        solver.cg_iter_pre += num_iters
        solver.cg_iter_tot += num_iters
        exit_code < 0 && return
    end

    # @timeit solver.to "find step predictor" begin
    return find_step(solver)
    # end

end

function sigma_update(solver::MySolver{T}) where {T}
    step_pred = min(
        minimum(solver.alpha; init = one(T)),
        solver.alpha_lin,
        minimum(solver.beta; init = one(T)),
        solver.beta_lin,
    )
    if (solver.mu > 1e-6)
        if (step_pred < 1 / sqrt(3))
            expon_used = 1.0
        else
            expon_used = max(solver.expon, T(3) * step_pred^2)
        end
    else
        expon_used = max(1, min(solver.expon, T(3) * step_pred^2))
    end
    dotXnSn = isempty(solver.Xn) ? zero(T) : dot(solver.Xn, solver.Sn)
    if dotXnSn < 0
        solver.sigma = T(0.8)
    else
        if LRO.num_scalars(solver.model) > 0
            tmp2 = dot(solver.Xn_lin', solver.Sn_lin)
        else
            tmp2 = 0
        end
        tmp12 =
            (dotXnSn + tmp2) / (
                LRO.num_scalars(solver.model) + sum(
                    Base.Fix1(LRO.side_dimension, solver.model),
                    LRO.matrix_indices(solver.model),
                    init = 0,
                )
            )
        tmp12 = convert(Float64, tmp12)
        mu = Float64(solver.mu)
        solver.sigma = min(1.0, ((tmp12) / mu) ^ Float64(expon_used))
    end

    return solver.sigma
end

function corrector(solver::MySolver{T}, halpha) where {T}
    solver.predict = false
    X = solver.sol_buffer
    if LRO.num_scalars(solver.model) > 0
        X[LRO.ScalarIndex] .=
            solver.X[LRO.ScalarIndex] .* solver.Si_lin .*
            solver.Rd[LRO.ScalarIndex] .+ solver.X[LRO.ScalarIndex] .+ (
                (solver.delX_lin .* solver.delS_lin) .* solver.Si_lin .-
                (solver.sigma * solver.mu) .* solver.Si_lin
            )
    end
    for mat_idx in LRO.matrix_indices(solver.model)
        i = mat_idx.value
        W = solver.W[mat_idx]
        # C = W.factor' * Rd * W.factor + diag(D) - diag((σμ)/D) - RNT   (in place)
        C = solver.kron_tmp2[i]
        mul!(solver.kron_tmp[i], W.factor', solver.Rd[mat_idx])
        mul!(C, solver.kron_tmp[i], W.factor)
        C .-= solver.RNT[i]
        d = solver.D[i]
        sm = solver.sigma * solver.mu
        # Cartesian indices avoid a vector wrapper for linear matrix indexing.
        indices = view(CartesianIndices(C), diagind(C))
        view(C, indices) .+= d .- sm ./ d
        # X[mat_idx] = W.factor * C * W.factor'
        my_kron!(X[mat_idx], W.factor, W.factor, C, solver.kron_tmp[i])
    end
    h = solver.y_buffer
    LRO.jtprod!(solver.workspace, X, h)
    h .= solver.Rp .- h

    # solving the linear system()
    if solver.kit == 0   # direct solver
        ldiv!(solver.dely, solver.cholBBBB, h)
    else
        A = MyA(solver.W, solver.workspace, solver.to)
        if solver.preconditioner == 0
            M = MyM_no(solver.to)
        elseif solver.preconditioner == 1
            M = halpha.cg_preconditioner
        else
            M = MyM_beta(solver.model, halpha.AAAATtau_diag)
        end

        @timeit solver.to "CG corrector" begin
            solver.dely, exit_code, num_iters = solve_cg(solver, A, h, M)
        end
        solver.cg_iter_cor += num_iters
        solver.cg_iter_tot += num_iters
        exit_code < 0 && return
    end

    # find delX, delS
    @timeit solver.to "find step corrector" begin
        find_step(solver)
    end
end

function predictor_trial_point!(solver, i)
    mat_idx = LRO.MatrixIndex(i)
    W = solver.W[mat_idx]
    solver.Xn[i] .= solver.X[mat_idx] .+ solver.alpha[i] .* solver.delX[i]
    solver.Sn[i] .= solver.S[mat_idx] .+ solver.beta[i] .* solver.delS[i]
    # R = W.factor_inv delX delS W.factor + W.factor' delS delX W.factor_inv'
    # As `delX` and `delS` are symmetric, the second term is the transpose of
    # the first one.
    A = solver.kron_tmp[i]
    B = solver.kron_tmp2[i]
    R = solver.sol_buffer[mat_idx]
    mul!(A, W.factor_inv, solver.delX[i])
    mul!(B, A, solver.delS[i])
    mul!(R, B, W.factor)
    transpose!(B, R)
    R .+= B
    # RNT[i] = -R ./ deed  with  deed[k,l] = D[i][k] + D[i][l]
    d = solver.D[i]
    solver.RNT[i] .= .-R ./ (d .+ d')
    return
end

function update_iterate!(solver, i, alpha_step, beta_step)
    mat_idx = LRO.MatrixIndex(i)
    @. solver.X[mat_idx] += alpha_step * solver.delX[i]
    LinearAlgebra.hermitianpart!(solver.X[mat_idx])
    @. solver.S[mat_idx] += beta_step * solver.delS[i]
    LinearAlgebra.hermitianpart!(solver.S[mat_idx])
    return
end

# `Diagonal(d) * L * Δ * L' * Diagonal(d)` given by its products so that the
# step lengths do not form it with matrix products. `tmp` has two columns.
struct ScaledDirection{T,M}
    d::Vector{T}
    L::M
    Δ::Matrix{T}
    tmp::Matrix{T}
end

function LinearAlgebra.mul!(
    w::AbstractVector,
    A::ScaledDirection,
    v::AbstractVector,
)
    u = view(A.tmp, :, 1)
    t = view(A.tmp, :, 2)
    u .= A.d .* v
    mul!(t, A.L', u)
    mul!(u, Symmetric(A.Δ, :U), t)
    mul!(w, A.L, u)
    w .*= A.d
    return w
end

function find_step(solver::MySolver{T}) where {T}
    if LRO.num_matrices(solver.model) > 0
        @timeit solver.to "find_step" begin
            for mat_idx in LRO.matrix_indices(solver.model)
                i = mat_idx.value
                W = solver.W[mat_idx]
                # The Jacobian product has consumed the RHS; reuse its storage.
                rhs_scratch = solver.sol_buffer[mat_idx]
                solver.delS[i] .=
                    solver.Rd[mat_idx] .+
                    LRO.unsafe_jprod(solver.workspace, solver.dely, mat_idx)
                # Ξ = W * delS * W.matrix'   (into kron_tmp[i], scratch kron_tmp2[i])
                Ξ = solver.kron_tmp[i]
                my_kron!(Ξ, W.matrix, W, solver.delS[i], solver.kron_tmp2[i])
                if solver.predict
                    # delX = symmetrize(-X - Ξ)
                    Ξ .= .-solver.X[mat_idx] .- Ξ
                    solver.delX[i] .= (Ξ .+ Ξ') ./ 2
                else
                    # delX = symmetrize((σμ) Si - X - Ξ + W.factor RNT W.factor')
                    K2 = rhs_scratch
                    my_kron!(
                        K2,
                        W.factor,
                        W.factor,
                        solver.RNT[i],
                        solver.kron_tmp2[i],
                    )
                    sm = solver.sigma * solver.mu
                    Ξ .= sm .* solver.Si[i] .- solver.X[mat_idx] .- Ξ .+ K2
                    solver.delX[i] .= (Ξ .+ Ξ') ./ 2
                end

                # determining steplength to stay feasible
                tmp = solver.step_tmp[i]
                delXb = ScaledDirection(
                    solver.DDsi[i],
                    W.factor_inv,
                    solver.delX[i],
                    tmp,
                )
                mimiX = LRO.lanczos_eigmin!(solver.eigen_workspaces[i], delXb)
                solver.alpha[i] =
                    mimiX > -1e-6 ? T(0.99) : min(T(1), -solver.tau / mimiX)

                delSb = ScaledDirection(
                    solver.DDsi[i],
                    W.factor',
                    solver.delS[i],
                    tmp,
                )
                mimiS = LRO.lanczos_eigmin!(solver.eigen_workspaces[i], delSb)
                solver.beta[i] =
                    mimiS > -1e-6 ? T(0.99) : min(T(1), -solver.tau / mimiS)
            end
        end
    end

    if LRO.num_scalars(solver.model) > 0
        find_step_lin(solver)
    else
        solver.alpha_lin = 1
        solver.beta_lin = 1
    end

    if solver.predict
        # solution update
        nblocks = LRO.num_matrices(solver.model)
        if Threads.nthreads() == 1 || nblocks <= 1
            for i in 1:nblocks
                predictor_trial_point!(solver, i)
            end
        else
            Threads.@threads for i in 1:nblocks
                predictor_trial_point!(solver, i)
            end
        end
    else
        copyto!(solver.yold, solver.y)
        alpha_step = min(minimum(solver.alpha; init = one(T)), solver.alpha_lin)
        beta_step = min(minimum(solver.beta; init = one(T)), solver.beta_lin)
        LinearAlgebra.axpy!(beta_step, solver.dely, solver.y)
        nblocks = LRO.num_matrices(solver.model)
        if Threads.nthreads() == 1 || nblocks <= 1
            for i in 1:nblocks
                update_iterate!(solver, i, alpha_step, beta_step)
            end
        else
            Threads.@threads for i in 1:nblocks
                update_iterate!(solver, i, alpha_step, beta_step)
            end
        end
    end

    return
end

function find_step_lin(solver::MySolver{T}) where {T}
    LRO.jtprod!(solver.model, solver.dely, solver.delS_lin, LRO.ScalarIndex)
    solver.delS_lin .*= -1
    solver.delS_lin .+= solver.Rd[LRO.ScalarIndex]
    if solver.predict
        solver.delX_lin .=
            .-solver.X[LRO.ScalarIndex] .- solver.X[LRO.ScalarIndex] .* solver.Si_lin .* solver.delS_lin
    else
        solver.delX_lin .=
            .-solver.X[LRO.ScalarIndex] .-
            solver.X[LRO.ScalarIndex] .* solver.Si_lin .* solver.delS_lin .+
            (solver.sigma * solver.mu) .* solver.Si_lin .+ solver.RNT_lin
    end
    mimiX_lin = minimum(
        t -> t[1] / t[2],
        zip(solver.delX_lin, solver.X[LRO.ScalarIndex]),
    )
    if mimiX_lin > -1e-6
        solver.alpha_lin = 0.99
    else
        solver.alpha_lin = min(1, -solver.tau / mimiX_lin)
    end
    mimiS_lin = minimum(
        t -> t[1] / t[2],
        zip(solver.delS_lin, solver.S[LRO.ScalarIndex]),
    )
    if mimiS_lin > -1e-6
        solver.beta_lin = 0.99
    else
        solver.beta_lin = min(1, -solver.tau / mimiS_lin)
    end

    if solver.predict
        # solution update
        solver.Xn_lin .=
            solver.X[LRO.ScalarIndex] .+ solver.alpha_lin .* solver.delX_lin
        solver.Sn_lin .=
            solver.S[LRO.ScalarIndex] .+ solver.beta_lin .* solver.delS_lin

        solver.RNT_lin .=
            .-(solver.delX_lin .* solver.delS_lin) .* solver.Si_lin
    else
        solver.X[LRO.ScalarIndex] .+=
            min(minimum(solver.alpha; init = one(T)), solver.alpha_lin) .*
            solver.delX_lin
        solver.S[LRO.ScalarIndex] .+=
            min(minimum(solver.beta; init = one(T)), solver.beta_lin) .*
            solver.delS_lin
        solver.S_lin_inv .= inv.(solver.S[LRO.ScalarIndex])
    end

    return
end
