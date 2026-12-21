module Solvers

export MySolver, solve, load, MyA, Halpha

using SparseArrays
using LinearAlgebra
import Statistics: mean
using Printf
using TimerOutputs
using MultiFloats
using ConjugateGradients
import NLPModels
import SolverCore
import LowRankOpt as LRO
# using MKLSparse
# using MKL

include("kron_etc.jl")

struct FactoredMatrix{T} <: AbstractMatrix{T}
    factor::Matrix{T}
    factor_inv::Matrix{T} # inv(factor)
    matrix::Matrix{T} # factor * factor_inv'
end
Base.size(A::FactoredMatrix) = size(A.matrix)
Base.getindex(A::FactoredMatrix, i, j) = Base.getindex(A.matrix, i, j)
# Sparse/dense multiplication requires native indices on 32-bit Julia.
_native_sparse_indices(A) = A
function _native_sparse_indices(A::SparseMatrixCSC{T}) where {T}
    return convert(SparseMatrixCSC{T,Int}, A)
end
# Multiply through the dense `matrix` field so we hit BLAS instead of the
# generic `AbstractMatrix` (getindex-based) fallback.
function Base.:*(A::FactoredMatrix, B::AbstractMatrix)
    return A.matrix * _native_sparse_indices(B)
end
function Base.:*(A::AbstractMatrix, B::FactoredMatrix)
    return _native_sparse_indices(A) * B.matrix
end
Base.:*(A::FactoredMatrix, B::FactoredMatrix) = A.matrix * B.matrix
function LinearAlgebra.mul!(
    C::AbstractMatrix,
    A::FactoredMatrix,
    B::AbstractVecOrMat,
    α::Number,
    β::Number,
)
    return LinearAlgebra.mul!(C, A.matrix, _native_sparse_indices(B), α, β)
end
function LinearAlgebra.mul!(
    C::AbstractMatrix,
    A::AbstractVecOrMat,
    B::FactoredMatrix,
    α::Number,
    β::Number,
)
    return LinearAlgebra.mul!(C, _native_sparse_indices(A), B.matrix, α, β)
end
function LinearAlgebra.mul!(
    C::AbstractMatrix,
    A::FactoredMatrix,
    B::FactoredMatrix,
    α::Number,
    β::Number,
)
    return LinearAlgebra.mul!(C, A.matrix, B.matrix, α, β)
end

mutable struct MySolver{T,M,W}
    # main options
    kit::Int64
    tol_cg::T
    tol_cg_up::T
    tol_cg_min::T
    eDIMACS::T
    preconditioner::Int64
    erank::Union{Int64,Vector{Int64}} # one rank, or one per matrix
    erank_tol::T
    aamat::Int64
    fig_ev::Int64
    verb::Int64
    initpoint::Int64
    timing::Int64
    maxit::Int64

    to::TimerOutput

    # model and preprocessed model data
    model::M
    # Jacobian products and Schur assembly of the free-variable model
    workspace::W

    predict::Bool

    # current iterate
    sigma::T
    tau::T
    mu::T
    expon::T
    iter::Int64
    DIMACS_error::T
    BBBB::Matrix{T}
    chol_work::Matrix{T} # reusable storage for the dense Schur factorization
    cholBBBB::Cholesky{T,Matrix{T}}

    status::Int

    regcount::Int

    err::NTuple{6,T}

    X::LRO.VectorizedConeVector{T,Vector{T}}
    S::LRO.VectorizedConeVector{T,Vector{T}}
    y::Vector{T}
    yold::Vector{T}
    delX::Vector{Matrix{T}}
    delS::Vector{Matrix{T}}
    dely::Vector{T}
    Xn::Vector{Matrix{T}}
    Sn::Vector{Matrix{T}}

    Si_lin::Vector{T}
    S_lin_inv::Vector{T}
    delX_lin::Vector{T}
    delS_lin::Vector{T}
    Xn_lin::Vector{T}
    Sn_lin::Vector{T}

    D::Vector{Vector{T}}
    W::LRO.ShapedConeVector{T,FactoredMatrix{T}}
    Si::Vector{Matrix{T}}
    DDsi::Vector{Vector{T}}

    Rp::Vector{T}
    Rd::LRO.VectorizedConeVector{T,Vector{T}}

    cg_iter_pre::Int64
    cg_iter_cor::Int64
    cg_iter_tot::Int64
    cg_data::CGData{T}

    alpha::Vector{T}
    beta::Vector{T}
    alpha_lin::T
    beta_lin::T

    itertime::Any
    tottime::Float64

    RNT::Vector{Matrix{T}}
    RNT_lin::Vector{T}

    y_buffer::Vector{T} # Bufer of the same size as `y`
    # Per-block dim×dim scratch reused by `my_kron!` and the matrix products in
    # `predictor`/`corrector`/`find_step`, avoiding temporary matrix products.
    kron_tmp::Vector{Matrix{T}}
    eigen_workspaces::Vector{LRO.EigenWorkspace{T}}
    kron_tmp2::Vector{Matrix{T}}
    # Per-block dim×2 scratch for the products of `ScaledDirection`
    step_tmp::Vector{Matrix{T}}
    # Newton RHS buffer; reused as block scratch after its Jacobian product.
    sol_buffer::LRO.VectorizedConeVector{T,Vector{T}}

    function MySolver{T}(
        kit::Int64,
        tol_cg::Float64,
        tol_cg_up::Float64,
        tol_cg_min::Float64,
        eDIMACS::Float64,
        preconditioner::Int64,
        erank::Union{Int64,Vector{Int64}},
        erank_tol::Float64,
        aamat::Int64,
        fig_ev::Int64,
        verb::Int64,
        initpoint::Int64,
        timing::Int64,
        maxit::Int64,
        dense_condition,
        model::LRO.DualModel{T},
    ) where {T}
        workspace = LRO.ModelWorkspace(LRO.primal_model(model); dense_condition)
        solver = new{T,typeof(model),typeof(workspace)}()
        solver.kit = kit
        solver.tol_cg = tol_cg
        solver.tol_cg_up = tol_cg_up
        solver.tol_cg_min = tol_cg_min
        solver.eDIMACS = eDIMACS
        solver.preconditioner = preconditioner
        solver.erank = erank
        solver.erank_tol = erank_tol
        solver.aamat = aamat
        solver.fig_ev = fig_ev
        solver.verb = verb
        solver.initpoint = initpoint
        solver.timing = timing
        solver.maxit = maxit
        solver.model = model
        solver.workspace = workspace
        return solver
    end
end

struct RankOneBlock{T}
    AU::SparseMatrixCSC{T,Int}
    contraction::SparseMatrixCSC{T,Int}
end

# See `set_corrections!`
const MAX_CORRECTIONS = 10

mutable struct MyM{T,M,F,C}
    const model::M # `LRO.ModelWorkspace`
    AAAATtau_fact::F
    const Umat::Vector{Matrix{T}}
    const Z::Vector{Matrix{T}}
    cholS::C
    const AAAAinvx::Vector{T}
    const yy2::Vector{T}
    const yyy2::Vector{T}
    const y33::Vector{T}
    const AyU::Vector{Matrix{T}}
    const chunk::Vector{Matrix{T}}
    const xx::Vector{Vector{T}}
    const yy::Vector{Matrix{T}}
    const y::Vector{T}
    # Number of corrections of the SMW formula, see `set_corrections!`
    corrections::Int
end

mutable struct Halpha{T,M,F}
    kit::Int64
    Umat::Vector{Matrix{T}}
    Z::Vector{Matrix{T}}
    cholS::Cholesky{T,Matrix{T}}
    AAAATtau::Union{Nothing,Matrix{T},SparseMatrixCSC{T,Int}}
    AAAATtau_diag::Vector{T}
    AAAATtau_fact::F
    cg_preconditioner::Union{Nothing,MyM{T,M,F,Cholesky{T,Matrix{T}}}}
    cg_assembly::Union{Nothing,NTuple{2,Matrix{T}}}
    cg_rank_one::Union{Nothing,Vector{RankOneBlock{T}}}
    # `diag(A_i' * A_i)` of each matrix block, for `aamat = 1`
    AtA_diag::Vector{Vector{T}}
    # Diagonal that replaces `sum_i A_i' * (W0_i ⊗ W0_i) * A_i`
    baseline::Vector{T}

    function Halpha{T,M,F}(kit::Int64) where {T,M,F}
        return new{T,M,F}(
            kit,
            Matrix{T}[],
            Matrix{T}[],
            Cholesky(zeros(T, 0, 0), 'U', 0),
            nothing,
            T[],
            nothing,
            nothing,
            nothing,
            nothing,
            Vector{T}[],
            T[],
        )
    end
end

function Halpha(solver::MySolver{T,M,W}) where {T,M,W}
    F = Union{Nothing,Diagonal{T,Vector{T}}}
    if LRO.num_scalars(solver.model) > 0
        factor =
            T == Float64 ? SparseArrays.CHOLMOD.Factor{T,Int} :
            Cholesky{T,Matrix{T}}
        F = Union{F,factor}
    end
    return Halpha{T,W,F}(solver.kit)
end

include("scaling.jl")

mutable struct Solver{T,S,H} <: SolverCore.AbstractOptimizationSolver
    const model::LRO.Model{T}
    # `solver` and `halpha` are those of the scaled model if there is a scaling
    solver::S
    halpha::H
    scaling::Union{Nothing,Scaling{T}}
    const stats::SolverCore.GenericExecutionStats{T,Vector{T},Vector{T},Any}
    const dense_condition::Any
end

function Solver{T}(src::Union{LRO.Model,LRO.DualModel}; kws...) where {T}
    model = LRO.primal_model(src)
    options = Dict(string(kw[1]) => kw[2] for kw in kws)
    stats = SolverCore.GenericExecutionStats(model)
    scaling = nothing
    if _use_scaling(get(options, "scaling", 0))
        scaling = Scaling(model)
        solver, halpha = _load(scale(model, scaling), options)
    else
        solver, halpha = _load(model, options)
    end
    dense_condition =
        get(options, "dense_condition", LRO.default_dense_condition())
    return Solver(model, solver, halpha, scaling, stats, dense_condition)
end

function _load(model::LRO.Model{T}, options) where {T}
    dual = LRO.dual_model(model)
    solver, halpha = load(dual, options; T)
    solver.X = LRO.VectorizedConeVector(zeros(T, dual.meta.nvar), dual.dim)
    solver.y = zeros(T, model.meta.nvar)
    return solver, halpha
end

function _use_scaling(value)
    if !(value in (0, 1))
        throw(ArgumentError("`scaling` must be 0 or 1, got $value"))
    end
    return value == 1
end

# LowRankOpt only passes the options to `solve!`, after building the solver.
function set_scaling!(solver::Solver, value)
    use = _use_scaling(value)
    if use == !isnothing(solver.scaling)
        return
    end
    scaling = use ? Scaling(solver.model) : nothing
    model = use ? scale(solver.model, scaling) : solver.model
    old = solver.solver
    options = Dict{String,Any}("dense_condition" => solver.dense_condition)
    solver.solver, solver.halpha = _load(model, options)
    for field in OPTION_FIELDS
        setproperty!(solver.solver, field, getproperty(old, field))
    end
    solver.scaling = scaling
    return
end

function LRO.MOI.get(solver::Solver, ::LRO.DualSolution)
    return LRO.VectorizedConeVector(-solver.stats.multipliers, solver.model.dim)
end

# Options stored in `MySolver`
const OPTION_FIELDS = (
    :kit,
    :tol_cg,
    :tol_cg_up,
    :tol_cg_min,
    :eDIMACS,
    :preconditioner,
    :erank,
    :erank_tol,
    :aamat,
    :fig_ev,
    :verb,
    :initpoint,
    :timing,
    :maxit,
)

const STATUS_MAP = [
    :unknown,
    :first_order,
    :infeasible, # An unbounded cone-variable dual certifies primal infeasibility.
    :unbounded, # An infeasible cone-variable dual may certify primal unboundedness.
    :max_iter,
    :exception,
]

function SolverCore.solve!(
    solver::Solver,
    model::NLPModels.AbstractNLPModel; # Same as `solver.model`, we can ignore
    kws...,
)
    start = time()
    for kw in kws
        if Symbol(kw[1]) == :scaling
            set_scaling!(solver, kw[2])
        end
    end
    scaling_time = time() - start
    for kw in kws
        field = Symbol(kw[1])
        if field == :scaling
            continue
        elseif field == :verbose
            field = :verb # TODO rename to :verbose to follow NLPModels convention
        end
        value = field == :erank ? _erank(kw[2]) : kw[2]
        setproperty!(solver.solver, field, value)
    end
    solver.solver.to = TimerOutput()
    solve(solver.solver, solver.halpha)
    solver.stats.status = STATUS_MAP[solver.solver.status+1]
    y = _unscaled_solution(solver.solver.y, solver.scaling)
    X = _unscaled_multipliers(solver.solver.X, solver.scaling)
    SolverCore.set_objective!(solver.stats, NLPModels.obj(solver.model, y))
    # The scaling preserves the objective values.
    SolverCore.set_solver_specific!(
        solver.stats,
        :dual_objective,
        -NLPModels.obj(solver.solver.model, solver.solver.X),
    )
    SolverCore.set_solution!(solver.stats, y)
    SolverCore.set_constraint_multipliers!(solver.stats, -X.x)
    solver.stats.elapsed_time = scaling_time + solver.solver.tottime
    solver.stats.iter = solver.solver.iter
    return
end

include("initial_point.jl")
include("prepare_W.jl")
include("predictor_corrector.jl")

const DEFAULT_OPTIONS = Dict{String,Any}(
    "kit" => 0,
    "tol_cg" => 1.0e-2,
    "tol_cg_up" => 0.5,
    "tol_cg_min" => 1.0e-7,
    "eDIMACS" => 1.0e-7,
    "preconditioner" => 1,
    "erank" => 1,
    "erank_tol" => 0.0,
    "aamat" => 2,
    "scaling" => 0,
    "fig_ev" => 0,
    "verb" => 1,
    "initpoint" => 0,
    "timing" => 1,
    "maxit" => 100,
    "dense_condition" => LRO.default_dense_condition(),
)

_erank(erank::Real) = Int64(erank)
_erank(erank::AbstractVector) = Vector{Int64}(erank)

block_erank(solver, i::Integer) = _block_erank(solver.erank, i)
_block_erank(erank::Int64, _) = erank
_block_erank(erank::Vector{Int64}, i) = erank[i]

function load(model, options::Dict; T = Float64)
    kit = Int64(get(options, "kit", 0))
    tol_cg = get(options, "tol_cg", 1.0e-2)
    tol_cg_up = get(options, "tol_cg_up", 0.5)
    tol_cg_min = get(options, "tol_cg_min", 1.0e-7)
    eDIMACS = get(options, "eDIMACS", 1.0e-7)
    preconditioner = Int64(get(options, "preconditioner", 1))
    erank = _erank(get(options, "erank", 1))
    erank_tol = Float64(get(options, "erank_tol", 0.0))
    aamat = Int64(get(options, "aamat", 2))
    fig_ev = Int64(get(options, "fig_ev", 0))
    verb = Int64(get(options, "verb", 1))
    initpoint = Int64(get(options, "initpoint", 0))
    timing = Int64(get(options, "timing", 1))
    maxit = Int64(get(options, "maxit", 100))
    dense_condition =
        get(options, "dense_condition", LRO.default_dense_condition())

    solver = MySolver{T}(
        kit,
        tol_cg,
        tol_cg_up,
        tol_cg_min,
        eDIMACS,
        preconditioner,
        erank,
        erank_tol,
        aamat,
        fig_ev,
        verb,
        initpoint,
        timing,
        maxit,
        dense_condition,
        model,
    )

    halpha = Halpha(solver)
    solver.cg_iter_tot = 0

    # Input parameters check
    if kit < 0 || kit > 1
        solver.kit = 0
        @printf(
            " ---Parameter kit out of range, setting kit = %1d\n",
            solver.kit
        )
    end
    if tol_cg < tol_cg_min && kit == 1
        solver.tol_cg = tol_cg_min
        @printf(
            " ---Parameter tol_cg smaller than tol_cg_min, setting tol_cg = %7.1e\n",
            solver.tol_cg
        )
    end
    if tol_cg_min > eDIMACS && kit == 1
        solver.tol_cg_min = eDIMACS
        @printf(
            " ---Parameter tol_cg_min switched to eDIMACS = %7.1e\n",
            eDIMACS
        )
    end
    if kit == 1 && (preconditioner < 0 || preconditioner > 4)
        solver.preconditioner = 1
        @printf(
            " ---Parameter preconditioner out of range, setting preconditioner = %1d\n",
            solver.preconditioner
        )
    end
    if any(<(0), erank)
        solver.erank = 1
        @printf(
            " ---Parameter erank negative, setting erank = %1d\n",
            solver.erank
        )
    end
    if initpoint < 0 || initpoint > 1
        solver.initpoint = 1
        @printf(
            " ---Parameter kit out of range, setting initpoint = %1d\n",
            solver.initpoint
        )
    end

    # @show model.A
    # @show size(model.A,1)
    # if min(size(model.A,1),size(model.A,2)) < 1
    #     solver.status = 0
    #     @show size(model.A)
    #     error("Data A empty")
    # end

    return solver, halpha
end

function solve(solver::MySolver, halpha::Halpha)
    t1 = time()
    if solver.verb > 0
        @printf(
            "\n *** Loraine.jl v%s ***\n",
            string(pkgversion(parentmodule(@__MODULE__)))
        )

        @printf(" Number of variables: %5d\n", solver.model.meta.ncon)
        @printf(" LMI constraints    : %5d\n", LRO.num_matrices(solver.model))
        if LRO.num_matrices(solver.model) > 0
            @printf(" Matrix size(s)     :")
            msizes = LRO.side_dimension.(
                Ref(solver.model),
                LRO.matrix_indices(solver.model),
            )
            Printf.format.(Ref(stdout), Ref(Printf.Format("%6d")), msizes)
            @printf("\n")
        end
        @printf(" Linear constraints : %5d\n", LRO.num_scalars(solver.model))
        if solver.kit>0
            @printf(" Preconditioner     : %5d\n", solver.preconditioner)
        else
            @printf(" Preconditioner     :  none, using direct solver\n")
        end

        @printf(" *** IP STARTS\n")
        if solver.verb < 2
            if solver.kit == 0
                @printf(" it        obj         error     CPU/it\n")
            else
                @printf(" it        obj         error     cg_iter   CPU/it\n")
            end
        else
            if solver.kit == 0
                @printf(
                    " it        obj         error      err1      err2      err3      err4      err5      err6     CPU/it\n"
                )
                @printf(
                    "                                p-eq-con   p-feas   d-eq-con   d-feas     d-gap  slackness         \n"
                )
                @printf(
                    "---------------------------------------------------------------------------------------------------\n"
                )
            else
                @printf(
                    " it        obj         error      err1      err2      err3      err4      err5      err6    cg_pre  cg_cor  CPU/it\n"
                )
            end
        end
    end

    setup_solver(solver::MySolver, halpha::Halpha)

    initial_point(solver)

    while solver.status == 0
        t2 = time()
        myIPstep(solver, halpha)
        solver.itertime = time()-t2

        solver.tol_cg = max(solver.tol_cg * solver.tol_cg_up, solver.tol_cg_min)

        check_convergence(solver)

        if solver.preconditioner == 4
            #         if (cg_iter2>erank*nlmi*sqrt(n)/1 && iter>sqrt(n)/60)||cg_iter2>100 %for SNL problems
            if (
                solver.cg_iter_cor / 2 >
                sum(
                    i -> block_erank(solver, i.value),
                    LRO.matrix_indices(solver.model);
                    init = 0,
                ) * sqrt(solver.model.meta.ncon)/20 &&
                solver.iter > sqrt(solver.model.meta.ncon) / 60
            ) || solver.cg_iter_cor > 100
                solver.preconditioner = 1
                solver.aamat = 2
                if solver.verb > 0
                    println("Switching to preconditioner 1")
                end
            end
        end
    end

    solver.tottime = time() - t1
    if solver.verb > 0
        if solver.kit == 1
            @printf(" *** Total CG iterations: %8.0d \n", solver.cg_iter_tot)
        end
        if solver.status == 1
            @printf(
                " *** Optimal solution found in %8.2f seconds\n",
                solver.tottime
            )
        end
    end
end

function setup_solver(solver::MySolver{T}, halpha::Halpha) where {T}
    solver.S = similar(solver.X)
    solver.Rd = similar(solver.X)
    solver.Rp = zeros(T, solver.model.meta.ncon)
    solver.y_buffer = similar(solver.Rp)
    solver.dely = similar(solver.Rp)
    solver.yold = similar(solver.y)
    solver.cg_data = CGData(length(solver.y), T)

    solver.delX = Matrix{T}[]
    solver.delS = Matrix{T}[]

    solver.D = Vector{T}[]
    solver.W = LRO.ShapedConeVector{T,FactoredMatrix{T}}(
        zeros(T, LRO.num_scalars(solver.model)),
        map(LRO.matrix_indices(solver.model)) do i
            dim = LRO.side_dimension(solver.model, i)
            return FactoredMatrix(
                zeros(T, dim, dim),
                zeros(T, dim, dim),
                zeros(T, dim, dim),
            )
        end,
    )
    solver.Si = Matrix{T}[]
    solver.DDsi = Vector{T}[]

    solver.alpha = zeros(LRO.num_matrices(solver.model))
    solver.beta = zeros(LRO.num_matrices(solver.model))

    solver.Xn = Matrix{T}[]
    solver.Sn = Matrix{T}[]
    solver.RNT = Matrix{T}[]

    solver.kron_tmp = Matrix{T}[]
    solver.kron_tmp2 = Matrix{T}[]
    solver.step_tmp = Matrix{T}[]
    solver.eigen_workspaces = LRO.EigenWorkspace{T}[]
    solver.sol_buffer = similar(solver.X)

    solver.regcount = 0

    solver.delS_lin = zeros(T, LRO.num_scalars(solver.model))
    solver.Si_lin = similar(solver.delS_lin)
    solver.delX_lin = similar(solver.delS_lin)
    solver.Xn_lin = similar(solver.delS_lin)
    solver.Sn_lin = similar(solver.delS_lin)
    solver.RNT_lin = similar(solver.delS_lin)
    for mat_idx in LRO.matrix_indices(solver.model)
        dim = LRO.side_dimension(solver.model, mat_idx)
        push!(solver.delX, zeros(T, dim, dim))
        push!(solver.delS, zeros(T, dim, dim))
        push!(solver.D, zeros(T, dim))
        push!(solver.Si, zeros(T, dim, dim))
        push!(solver.DDsi, zeros(T, dim))
        push!(solver.Xn, zeros(T, dim, dim))
        push!(solver.Sn, zeros(T, dim, dim))
        push!(solver.RNT, zeros(T, dim, dim))
        push!(solver.kron_tmp, zeros(T, dim, dim))
        push!(solver.kron_tmp2, zeros(T, dim, dim))
        push!(solver.step_tmp, zeros(T, dim, 2))
        push!(solver.eigen_workspaces, LRO.EigenWorkspace(solver.kron_tmp[end]))
    end

    if solver.erank isa Vector{Int64} &&
       length(solver.erank) != LRO.num_matrices(solver.model)
        throw(
            DimensionMismatch(
                "`erank` has $(length(solver.erank)) entries but the problem has $(LRO.num_matrices(solver.model)) matrices",
            ),
        )
    end

    halpha.Umat = Matrix{T}[]
    halpha.cg_preconditioner = nothing
    halpha.cg_assembly = nothing
    halpha.cg_rank_one = nothing
    halpha.Z = Matrix{T}[]
    ncon = solver.model.meta.ncon
    halpha.AAAATtau = nothing
    halpha.AAAATtau_diag = zeros(T, ncon)
    halpha.AAAATtau_fact = nothing
    empty!(halpha.AtA_diag)
    empty!(halpha.baseline)

    for mat_idx in LRO.matrix_indices(solver.model)
        dim = LRO.side_dimension(solver.model, mat_idx)
        # With `erank_tol`, the rank is only known once `W` is available.
        rank =
            solver.erank_tol > 0 ? 0 :
            min(dim, block_erank(solver, mat_idx.value))
        push!(halpha.Umat, zeros(T, dim, rank))
        push!(halpha.Z, zeros(T, dim, dim))
        # tmp = Matrix(I(dim))
        # push!(halpha.cholS,cholesky(tmp))
    end

    if solver.kit == 1
        if LRO.num_matrices(solver.model) == 0
            if solver.verb > 0
                @warn("Switching to a direct solver, no LMIs")
            end
            solver.kit = 0
        elseif LRO.num_matrices(solver.model) > 0 &&
               solver.erank_tol <= 0 &&
               all(LRO.matrix_indices(solver.model)) do i
                   return block_erank(solver, i.value) >=
                          LRO.side_dimension(solver.model, i) - 1
               end
            if solver.verb > 0
                @warn(
                    "Switching to a direct solver, erank bigger than matrix size"
                )
            end
            solver.kit = 0
        end
    end

    if solver.kit == 0   # if direct solver; compute the Hessian matrix
        solver.BBBB = zeros(T, ncon, ncon)
        solver.chol_work = zeros(T, ncon, ncon)
    end
    if solver.kit == 1 && solver.preconditioner in (1, 4)
        init_AAAATtau!(halpha, solver.workspace, T)
        buffers = cg_assembly!(halpha, T, ncon, sum(length, halpha.Umat))
        # Placeholder factors are replaced before the first CG application.
        halpha.cholS = Cholesky(buffers[2], 'U', 0)
        halpha.cg_preconditioner = make_preconditioner(halpha, solver.workspace)
        if solver.preconditioner == 1 && has_rank_one_formula(halpha)
            cg_rank_one!(halpha, solver.workspace)
        end
    end
end

function myIPstep(solver::MySolver{T}, halpha::Halpha) where {T}
    solver.iter += 1
    if solver.iter > solver.maxit
        solver.status = 4
        if solver.verb > 0
            @warn("Stopped by iteration limit (stopping status = 4)")
        end
    end
    solver.cg_iter_pre = 0
    solver.cg_iter_cor = 0

    find_mu(solver)

    # @timeit solver.to "prepare W" begin
    prepare_W(solver)
    # end

    ## predictor
    @timeit solver.to "predictor" begin
        predictor(solver, halpha::Halpha)
    end
    # The linear solver failed, there is no direction for the corrector.
    solver.status in (3, 5) && return

    sigma_update(solver)

    ## corrector
    @timeit solver.to "corrector" begin
        corrector(solver, halpha)
    end
end

function find_mu(solver)
    solver.mu =
        dot(solver.X, solver.S) / (
            LRO.num_scalars(solver.model) + sum(
                Base.Fix1(LRO.side_dimension, solver.model),
                LRO.matrix_indices(solver.model),
                init = 0,
            )
        )
    return solver.mu
end

function check_convergence(solver)

    # DIMACS error evaluation
    pobj = NLPModels.obj(solver.model, solver.X)
    dobj = LRO.dual_obj(solver.model, solver.y)
    solver.err = LRO.errors(
        solver.model,
        solver.X;
        y = solver.y,
        primal_err = solver.Rp,
        dual_slack = solver.S,
        dual_err = solver.Rd,
        pobj = pobj,
        dobj = dobj,
        workspace = solver.eigen_workspaces,
    )

    # `err[5]` may be negative so we need `abs`
    DIMACS_error = sum(abs, solver.err)
    if solver.verb > 0 && solver.status == 0
        #@sprintf("%3.0d %16.8e %9.2e %9.2e %9.2e %9.2e %9.2e %9.2e %9.2e %8.0d %9.0d %8.1e %6.0d %8.2f\n', iter, y[1:ddnvar]"*ddc[:], DIMACS_error, err[1], err[2], err[3], err[4], err[5], err[6], cg_iter1, cg_iter2, eq_norm, arank, titi)
        # @printf("%3.0d %16.8e %9.2e %9.2e %9.2e %9.2e %9.2e %9.2e %9.2e %8.0d %9.0d %6.0d\n", iter, dot(y, ctmp'), DIMACS_error, err[1], err[2], err[3], err[4], err[5], err[6], cg_iter1, cg_iter2, cg_iter2)
        if solver.verb > 1
            if solver.kit == 0
                @printf(
                    "%3.0d %16.8e %9.2e %9.2e %9.2e %9.2e %9.2e %9.2e %9.2e %8.2f\n",
                    solver.iter,
                    dobj,
                    DIMACS_error,
                    solver.err[1],
                    solver.err[2],
                    solver.err[3],
                    solver.err[4],
                    solver.err[5],
                    solver.err[6],
                    solver.itertime
                )
            else
                @printf(
                    "%3.0d %16.8e %9.2e %9.2e %9.2e %9.2e %9.2e %9.2e %9.2e %7.0d %7.0d %8.2f\n",
                    solver.iter,
                    dobj,
                    DIMACS_error,
                    solver.err[1],
                    solver.err[2],
                    solver.err[3],
                    solver.err[4],
                    solver.err[5],
                    solver.err[6],
                    solver.cg_iter_pre,
                    solver.cg_iter_cor,
                    solver.itertime
                )
            end
        else
            if solver.kit == 0
                @printf(
                    "%3.0d %16.8e %9.2e %8.2f\n",
                    solver.iter,
                    dobj,
                    DIMACS_error,
                    solver.itertime
                )
            else
                @printf(
                    "%3.0d %16.8e %9.2e %9.0d %8.2f\n",
                    solver.iter,
                    dobj,
                    DIMACS_error,
                    solver.cg_iter_pre + solver.cg_iter_cor,
                    solver.itertime
                )
            end
        end
    end

    if DIMACS_error < solver.eDIMACS
        solver.status = 1
        if solver.verb > 0
            println("Primal objective: ", dobj)
            println("Dual objective:   ", pobj)
        end
    end

    if pobj < -1e55
        solver.status = 2
        if solver.verb > 0
            @warn("Problem probably infeasible (stopping status = 2)")
        end
    elseif dobj > 1e55
        solver.status = 3
        if solver.verb > 0
            @warn("Problem probably unbounded (stopping status = 3)")
        end
    elseif any(isnan, solver.err)
        solver.status = 5
        if solver.verb > 0
            @warn("Got NaN (stopping status = 5)")
        end
    end
end

```Functions for the iterative solver follow```

struct MyA{T,M}
    W::LRO.ShapedConeVector{T,FactoredMatrix{T}}
    model::M # `LRO.ModelWorkspace`
    to::TimerOutputs.TimerOutput
end

function (t::MyA)(Ax::Vector, x::Vector)
    @timeit t.to "Ax" begin
        LRO.eval_schur_complement!(t.model, t.W, x, Ax)
    end
end

struct MyM_no
    to::TimerOutputs.TimerOutput
end

function (t::MyM_no)(Mx::Vector{T}, x::Vector{T}) where {T}
    return copy!(Mx, x)
end

function Prec_for_CG_beta(solver::MySolver{T}, halpha) where {T}
    nlmi = LRO.num_matrices(solver.model)
    nvar = solver.model.meta.ncon

    ntot=0
    if nlmi > 0
        for i in LRO.matrix_indices(solver.model)
            ntot = ntot + size(solver.W[i], 1)
        end
    end

    fill!(halpha.AAAATtau_diag, zero(T))
    if nlmi > 0
        for i in LRO.matrix_indices(solver.model)
            ilmi = i.value
            n = size(solver.W[i], 1)
            k = min(n, block_erank(solver, ilmi))
            F = eigen(solver.W[i])
            lambdaf = F.values
            lambda_s = lambdaf[1:(n-k)]

            if isempty(lambda_s)
                # The selected rank covers this block (e.g. a 1x1 PSD block).
                # Keep a positive baseline; for 1x1 this gives W0 = W and U = 0.
                ttau = minimum(lambdaf)
            elseif solver.aamat == 0
                ttau = minimum(lambda_s)
            else
                ttau = (minimum(lambda_s) + mean(lambda_s)) / 2 - T(1e-14)
            end
            if solver.aamat < 3
                halpha.AAAATtau_diag .+= ttau^2
            end
        end
        if LRO.num_scalars(solver.model) > 0
            tmp = zeros(eltype(halpha.AAAATtau_diag), nvar, nvar)
            LRO.add_schur_complement!(
                solver.workspace,
                solver.X[LRO.ScalarIndex] .* solver.S_lin_inv,
                LRO.ScalarIndex,
                tmp,
            )
            halpha.AAAATtau_diag .+= diag(tmp)
        end
    end
end

struct MyM_beta{M,V}
    model::M
    AAAATtau::V
end

function (t::MyM_beta)(Mx::Vector{T}, x::Vector{T}) where {T}
    @. Mx = x / t.AAAATtau
end

# The first buffer is only used by the rank-one formula
function cg_assembly!(halpha, ::Type{T}, nvar, sizeS) where {T}
    buffers = halpha.cg_assembly
    size_t = has_rank_one_formula(halpha) ? (nvar, sizeS) : (0, 0)
    if isnothing(buffers) ||
       size(buffers[1]) != size_t ||
       size(buffers[2], 1) != sizeS
        # Let the previous buffers be freed before allocating the new ones.
        halpha.cg_assembly = nothing
        buffers = (zeros(T, size_t), zeros(T, sizeS, sizeS))
        halpha.cg_assembly = buffers
    end
    return buffers
end

# The pattern of A_j*u is independent of u. Cache its sparse rows and the
# contraction that fills their nonzeros, avoiding sparse assembly each iteration.

function RankOneBlock(workspace, i)
    J = workspace.coefficient_buffer[i.value]
    n = Int(LRO.side_dimension(workspace, i))
    nvar = Int(workspace.model.meta.nvar)
    entries, constraints, coefficients = findnz(J)
    rows = mod.(entries .- 1, n) .+ 1
    cols = div.(entries .- 1, n) .+ 1
    AU = sparse(
        Int.(constraints),
        Int.(rows),
        ones(eltype(J), length(entries)),
        nvar,
        n,
    )
    # Map each A_j[p,q] to the stored slot for (j,p) in AU.
    slots = SparseMatrixCSC{Int,Int}(AU)
    nonzeros(slots) .= eachindex(nonzeros(slots))
    targets = getindex.(Ref(slots), constraints, rows)
    contraction = sparse(targets, Int.(cols), coefficients, nnz(AU), n)
    return RankOneBlock(AU, contraction)
end

function cg_rank_one!(halpha, workspace)
    blocks = halpha.cg_rank_one
    if isnothing(blocks)
        blocks =
            [RankOneBlock(workspace, i) for i in LRO.matrix_indices(workspace)]
        halpha.cg_rank_one = blocks
    end
    return blocks
end

function rank_one_product!(t, block::RankOneBlock, U, Z, weights)
    values = nonzeros(block.AU)
    mul!(values, block.contraction, view(U, :, 1))
    row_weights = view(weights, rowvals(block.AU))
    @. values *= -row_weights
    mul!(t, block.AU, Z)
    return t
end

all_rank_one(halpha) = all(U -> size(U, 2) == 1, halpha.Umat)

# `prec_alpha_S!` needs a diagonal `AAAATtau`
function has_rank_one_formula(halpha)
    return isnothing(halpha.AAAATtau) && all_rank_one(halpha)
end

# Number of eigenvalues (in increasing order) above `tol` times the smallest
# one, at most `max_rank`. Round-off can make the smallest one nonpositive.
function numerical_rank(values, tol, max_rank)
    floor = max(first(values), eps(eltype(values)) * last(values))
    return min(max_rank, count(>(tol * floor), values))
end

# The rank may differ between iterations, unlike the rank set by `erank` only.
function adaptive_cg_scaling!(solver::MySolver{T}, halpha, i) where {T}
    workspace, W = solver.eigen_workspaces[i.value], solver.W[i].matrix
    values, vectors =
        LRO.eigen!(workspace, copyto!(workspace.scratch, W); vectors = true)
    n = size(W, 1)
    max_rank = min(n, block_erank(solver, i.value))
    k = numerical_rank(values, solver.erank_tol, max_rank)
    if size(halpha.Umat[i.value], 2) != k
        halpha.Umat[i.value] = zeros(T, n, k)
        # Its buffers have the size of the previous `Umat`.
        halpha.cg_preconditioner = nothing
    end
    return cg_scaling!(
        halpha.Umat[i.value],
        halpha.Z[i.value],
        values,
        vectors,
        W,
        solver.aamat,
    )
end

# W = W0 + U*U', so the Cholesky factor for the preconditioner is
# chol(2W0 + U*U') = chol(2W - U*U'). Reuse the spectral and factor buffers.
function cg_scaling!(U, Z, workspace, W, aamat)
    values, vectors =
        LRO.eigen!(workspace, copyto!(workspace.scratch, W); vectors = true)
    return cg_scaling!(U, Z, values, vectors, W, aamat)
end

function cg_scaling!(U, Z, values, vectors, W, aamat)
    n, k = size(U)
    small = view(values, 1:(n-k))
    tau = if isempty(small)
        minimum(values)
    elseif aamat == 0
        minimum(small)
    else
        (minimum(small) + mean(small)) / 2 - 1.0e-14
    end
    large = (n-k+1):n
    U .= view(vectors, :, large) .* sqrt.(transpose(view(values, large)) .- tau)
    mul!(Z, U, U', -one(eltype(Z)), zero(eltype(Z)))
    @. Z += 2 * W
    LinearAlgebra.hermitianpart!(Z)
    cholesky!(Hermitian(Z, :L))
    tril!(Z)
    return tau
end

# `AAAATtau = baseline * I + C_lin * Diagonal(X_lin ./ S_lin) * C_lin'` where
# `C_lin` is, up to sign, the transposed Jacobian of the scalar constraints
# (`scalar_jacobian_transpose` of the workspace). When each scalar
# constraint involves at most one entry of `y`, e.g., bounds as in the `vib`
# and `tru` problems, it is diagonal and `AAAATtau` is `nothing` while
# `AAAATtau_fact` is the `Diagonal`. Otherwise, `AAAATtau` is sparse with the
# sparsity pattern of `C_lin * C_lin'` and `AAAATtau_fact` is its sparse
# Cholesky factorization, whose symbolic analysis is reused.
# When this pattern is dense, a dense `Matrix` would make the factorization
# faster but not the triangular solves of each CG iteration so it does not seem
# worth it for now. CHOLMOD only supports `Float64` so we use a dense `Matrix`
# for other types.
function init_AAAATtau!(halpha, workspace, ::Type{T}) where {T}
    if halpha.AAAATtau isa AbstractMatrix{T} ||
       (isnothing(halpha.AAAATtau) && halpha.AAAATtau_fact isa Diagonal{T})
        return
    end
    C = workspace.scalar_jacobian_transpose
    if all(k -> length(nzrange(C, k)) <= 1, axes(C, 2))
        halpha.AAAATtau = nothing
        halpha.AAAATtau_fact = Diagonal(zeros(T, workspace.model.meta.nvar))
        return
    end
    # The values are positive so no entry of the pattern cancels out
    pattern = SparseMatrixCSC(size(C)..., C.colptr, C.rowval, ones(T, nnz(C)))
    H = _native_sparse_indices(pattern * pattern' + I)
    halpha.AAAATtau = T == Float64 ? H : Matrix(H)
    halpha.AAAATtau_fact = nothing
    return
end

_zero_entries!(H::SparseMatrixCSC) = fill!(nonzeros(H), zero(eltype(H)))
_zero_entries!(H::Matrix) = fill!(H, zero(eltype(H)))

# The factorization may have failed; check it with `issuccess`.
_cholesky!(::Nothing, H) = cholesky(Hermitian(H); check = false)
function _cholesky!(F::SparseArrays.CHOLMOD.Factor, H)
    return cholesky!(F, Hermitian(H); check = false)
end
function _cholesky!(F::Cholesky, H::Matrix)
    copyto!(F.factors, H)
    return cholesky!(Hermitian(F.factors); check = false)
end

# Near the solution, the diagonal of `H` spreads over more orders of magnitude
# than the precision of `T`, so `H` can be numerically singular. It is only used
# in the preconditioner, so we may increase its diagonal. The increase is
# relative to each entry, as a multiple of `I` would swamp the small ones.
function _regularized_cholesky!(F, H)
    T = eltype(H)
    F = _cholesky!(F, H)
    increase = 100 * eps(T)
    while !issuccess(F)
        increase > 1 && throw(PosDefException(1))
        for i in axes(H, 1)
            H[i, i] *= 1 + increase
        end
        F = _cholesky!(F, H)
        increase *= 100
    end
    return F
end

function fill_AAAATtau!(halpha, solver, baseline)
    C = LRO.jac(solver.model, LRO.ScalarIndex)
    rows, values = rowvals(C), nonzeros(C)
    X = solver.X[LRO.ScalarIndex]
    H = halpha.AAAATtau
    if isnothing(H)
        d = halpha.AAAATtau_fact.diag
        copyto!(d, baseline)
        for k in axes(C, 2)
            w = X[k] * solver.S_lin_inv[k]
            for p in nzrange(C, k)
                d[rows[p]] += w * abs2(values[p])
            end
        end
        return
    end
    _zero_entries!(H)
    for i in axes(H, 1)
        H[i, i] = baseline[i]
    end
    for k in axes(C, 2)
        w = X[k] * solver.S_lin_inv[k]
        for p in nzrange(C, k), q in nzrange(C, k)
            H[rows[q], rows[p]] += w * values[q] * conj(values[p])
        end
    end
    halpha.AAAATtau_fact = _regularized_cholesky!(halpha.AAAATtau_fact, H)
    return
end

function factor_preconditioner!(halpha, S)
    # Checked factorization either succeeds with upper storage and info = 0,
    # or throws. Keep the wrapper already referencing this buffer on success.
    cholesky!(Hermitian(S))
    factor = halpha.cholS
    if factor.factors !== S || factor.uplo != 'U' || factor.info != 0
        halpha.cholS = Cholesky(S, 'U', 0)
    end
    return
end

# `diag(A_i' * A_i)`, i.e., the squared norms of the coefficient matrices of
# each variable in matrix `i`. The coefficients do not change, so this is
# computed once.
function init_AtA_diag!(halpha::Halpha{T}, solver) where {T}
    nvar = solver.model.meta.ncon
    length(halpha.baseline) == nvar && return
    resize!(halpha.baseline, nvar)
    empty!(halpha.AtA_diag)
    buffer = solver.workspace.coefficient_buffer
    for i in LRO.matrix_indices(solver.model)
        if isnothing(buffer)
            push!(halpha.AtA_diag, ones(T, nvar))
            continue
        end
        J = buffer[i.value]
        @assert size(J, 2) == nvar
        push!(halpha.AtA_diag, T.(vec(sum(abs2, J; dims = 1))))
    end
    return
end

# The cancellation in the SMW formula for `D + V * V'` grows with the ratio of
# `V * V'` and `D`. Near the solution, no correction can recover the lost digits
# and the preconditioner may become indefinite. So add a tiny multiple of the
# diagonal of `V * V' = A' * (U * U' ⊗ Z * Z') * A`, where `Z * Z' = 2W - U * U'`,
# to `D`. We ignore the products of different entries of a column of `A`, as only
# the order of magnitude matters.
function bound_cancellation!(d::Vector{T}, buffer, U, W, i) where {T}
    (isnothing(buffer) || size(U, 2) == 0) && return
    J = buffer[i]
    n = size(U, 1)
    factor = eps(T)^(3 // 4)
    for v in axes(J, 2)
        total = zero(T)
        for l in nzrange(J, v)
            b, a = divrem(Int(rowvals(J)[l]) - 1, n) .+ 1
            Ua = Ub = zero(T)
            for j in axes(U, 2)
                Ua += abs2(U[a, j])
                Ub += abs2(U[b, j])
            end
            total += abs2(nonzeros(J)[l]) * Ub * (2 * W[a, a] - Ua)
        end
        d[v] += factor * total
    end
    return
end

function Prec_for_CG_tilS_prep(solver::MySolver{T}, halpha) where {T}
    @timeit solver.to "prec" begin
        nvar = solver.model.meta.ncon

        init_AAAATtau!(halpha, solver.workspace, T)
        init_AtA_diag!(halpha, solver)
        baseline = halpha.baseline
        fill!(baseline, zero(T))
        total = zero(T)

        if LRO.num_matrices(solver.model) > 0
            for i in LRO.matrix_indices(solver.model)
                ilmi = i.value
                ttau = if solver.erank_tol > 0
                    adaptive_cg_scaling!(solver, halpha, i)
                else
                    cg_scaling!(
                        halpha.Umat[ilmi],
                        halpha.Z[ilmi],
                        solver.eigen_workspaces[ilmi],
                        solver.W[i].matrix,
                        solver.aamat,
                    )
                end

                if solver.aamat < 3
                    total += ttau^2
                    if solver.aamat == 1
                        baseline .+= ttau^2 .* halpha.AtA_diag[ilmi]
                    end
                end
            end
        end
        if solver.aamat == 1
            # Variables that appear in no matrix keep the identity baseline
            for j in eachindex(baseline)
                if iszero(baseline[j])
                    baseline[j] = total
                end
            end
        else
            fill!(baseline, total)
        end
        for i in LRO.matrix_indices(solver.model)
            bound_cancellation!(
                baseline,
                solver.workspace.coefficient_buffer,
                halpha.Umat[i.value],
                solver.W[i].matrix,
                i.value,
            )
        end

        # Factorize once here; `AAAATtau` is constant for the whole predictor/corrector
        # CG solve, so this avoids re-factorizing it on every single CG iteration.
        fill_AAAATtau!(halpha, solver, baseline)

        if isnothing(halpha.cg_preconditioner)
            halpha.cg_preconditioner =
                make_preconditioner(halpha, solver.workspace)
        end

        if has_rank_one_formula(halpha)
            # Reuse the application's scratch; y_buffer holds the live RHS.
            weights = halpha.cg_preconditioner.AAAAinvx
            weights .= sqrt.(1 ./ halpha.AAAATtau_fact.diag)
            S = prec_alpha_S!(solver, halpha, weights)
        else
            S = structured_S!(solver, halpha)
        end

        # Schur complement for the SMW formula
        LinearAlgebra.hermitianpart!(S)
        indices = view(CartesianIndices(S), diagind(S))
        view(S, indices) .+= one(T)
        # The previous preconditioner is dead; its factor may share this buffer.
        factor_preconditioner!(halpha, S)
    end
end

# One workspace per predictor/corrector CG solve, reused by every application.

function MyM(
    model,
    factor,
    U::Vector{Matrix{T}},
    Z,
    chol,
    workspace = nothing,
) where {T}
    return MyM{T,typeof(model),typeof(factor),typeof(chol)}(
        model,
        factor,
        U,
        Z,
        chol,
        workspace,
    )
end

function make_preconditioner(halpha::Halpha{T,M,F}, workspace::M) where {T,M,F}
    return MyM{T,M,F,Cholesky{T,Matrix{T}}}(
        workspace,
        halpha.AAAATtau_fact,
        halpha.Umat,
        halpha.Z,
        halpha.cholS,
        halpha.cg_preconditioner,
    )
end

function MyM{T,M,F,C}(
    model,
    AAAATtau_fact,
    Umat::Vector{Matrix{T}},
    Z::Vector{Matrix{T}},
    cholS,
    workspace = nothing,
) where {T,M,F,C}
    if workspace isa MyM{T,M,F,C} &&
       workspace.model === model &&
       workspace.Umat === Umat &&
       workspace.Z === Z
        workspace.AAAATtau_fact = AAAATtau_fact
        workspace.cholS = cholS
        workspace.corrections = 0
        return workspace
    end
    if !isnothing(workspace)
        # Refresh the factors each iteration, keeping the application buffers.
        return MyM{T,M,F,C}(
            model,
            AAAATtau_fact,
            Umat,
            Z,
            cholS,
            workspace.AAAAinvx,
            workspace.yy2,
            workspace.yyy2,
            workspace.y33,
            workspace.AyU,
            workspace.chunk,
            workspace.xx,
            workspace.yy,
            workspace.y,
            0,
        )
    end
    nvar = model.model.meta.nvar
    sizeS = sum(length, Umat; init = 0)
    return MyM{T,M,F,C}(
        model,
        AAAATtau_fact,
        Umat,
        Z,
        cholS,
        zeros(T, nvar),
        zeros(T, nvar),
        zeros(T, nvar),
        zeros(T, sizeS),
        [zeros(T, size(u)) for u in Umat],
        [zeros(T, size(u)) for u in Umat],
        [zeros(T, size(u, 1)) for u in Umat],
        [zeros(T, size(z)) for z in Z],
        zeros(T, sizeS),
        0,
    )
end

function prec_alpha_S!(solver::MySolver{T}, halpha, weights) where {T}
    @timeit solver.to "prec3" begin
        sizeS = sum(length, halpha.Umat; init = 0)
        t, S = cg_assembly!(halpha, T, solver.model.meta.ncon, sizeS)
        blocks = cg_rank_one!(halpha, solver.workspace)
        offset = 0
        for i in LRO.matrix_indices(solver.model)
            n = size(halpha.Z[i.value], 1)
            # Native ranges keep SparseArrays multiplication valid on 32-bit.
            columns = Int(offset+1):Int(offset+n)
            rank_one_product!(
                view(t, :, columns),
                blocks[i.value],
                halpha.Umat[i.value],
                halpha.Z[i.value],
                weights,
            )
            offset += n
        end
        mul!(S, t', t)
    end
    return S
end

# `S = V' * (AAAATtau \ V)` where the block of `V` of matrix `i` is
# `A_i' * (U_i ⊗ Z_i) = B_i * (I ⊗ Z_i)` with `B_i = A_i' * (U_i ⊗ I)`.
# `B_i` is as sparse as `A_i`, unlike `V`, so `V` is not formed.
function structured_S!(solver::MySolver{T}, halpha) where {T}
    @timeit solver.to "prec4" begin
        nvar = solver.model.meta.ncon
        sizeS = sum(length, halpha.Umat; init = 0)
        _, S = cg_assembly!(halpha, T, nvar, sizeS)
        B = low_rank_factor(solver.workspace, halpha.Umat, nvar)
        gram_solve!(S, halpha.AAAATtau_fact, B)
        offset = 0
        for i in eachindex(halpha.Umat)
            n, k = size(halpha.Umat[i])
            Z = LowerTriangular(halpha.Z[i])
            for _ in 1:k
                block = (offset+1):(offset+n)
                rmul!(view(S, :, block), Z)
                lmul!(Z', view(S, block, :))
                offset += n
            end
        end
    end
    return S
end

# The matrix `[A_1' * (U_1 ⊗ I) A_2' * (U_2 ⊗ I) ...]`
function low_rank_factor(workspace, Umat::Vector{Matrix{T}}, nvar) where {T}
    rows, cols, vals = Int[], Int[], T[]
    offset = 0
    for i in eachindex(Umat)
        U = Umat[i]
        n, k = size(U)
        if k > 0
            entries, constraints, coefficients =
                findnz(workspace.coefficient_buffer[i])
            for j in 1:k, l in eachindex(entries)
                q, p = divrem(Int(entries[l]) - 1, n)
                push!(rows, constraints[l])
                push!(cols, offset + (j - 1) * n + p + 1)
                push!(vals, coefficients[l] * U[q+1, j])
            end
        end
        offset += n * k
    end
    return sparse(rows, cols, vals, Int(nvar), offset)
end

# S = B' * (F \ B)
function gram_solve!(S, F::Diagonal, B)
    X = copy(B)
    rows, values = rowvals(X), nonzeros(X)
    for l in eachindex(rows)
        values[l] /= sqrt(F.diag[rows[l]])
    end
    return gram!(S, X)
end

function gram_solve!(S, F::SparseArrays.CHOLMOD.Factor, B)
    return gram!(S, sparse_forward_solve(sparse(F.L), invperm(F.p), B))
end

gram_solve!(S, F, B) = mul!(S, B', F \ Matrix(B))

# `L \ B[p, :]` where `L` is a sparse Cholesky factor and `ip` is the inverse of
# the permutation `p`. CHOLMOD needs a time proportional to the number of
# nonzeros of `L` for each column, even when the result is very sparse.
function sparse_forward_solve(L, ip, B::SparseMatrixCSC{T}) where {T}
    n = size(L, 1)
    Lr, Lv = rowvals(L), nonzeros(L)
    # The rows of `L` are sorted, so the diagonal entry is the first one of its
    # column and the second one is the parent in the elimination tree.
    parent = map(axes(L, 2)) do j
        range = nzrange(L, j)
        return length(range) > 1 ? Int(Lr[range[2]]) : 0
    end
    x = zeros(T, n)
    mark = zeros(Int, n)
    # The nonzeros of a column are the ancestors of the ones of `B`. `order`
    # has them in topological order in its last entries.
    order, path = zeros(Int, n), zeros(Int, n)
    colptr = ones(Int, size(B, 2) + 1)
    rows, values = Int[], T[]
    sizehint!(rows, 4 * nnz(B))
    sizehint!(values, 4 * nnz(B))
    for c in axes(B, 2)
        top = n + 1
        for l in nzrange(B, c)
            i = ip[rowvals(B)[l]]
            x[i] = nonzeros(B)[l]
            len = 0
            while i != 0 && mark[i] != c
                mark[i] = c
                len += 1
                path[len] = i
                i = parent[i]
            end
            while len > 0
                top -= 1
                order[top] = path[len]
                len -= 1
            end
        end
        for o in top:n
            j = order[o]
            range = nzrange(L, j)
            xj = x[j] / Lv[first(range)]
            x[j] = zero(T)
            for l in (first(range)+1):last(range)
                @inbounds x[Lr[l]] -= Lv[l] * xj
            end
            push!(rows, j)
            push!(values, xj)
        end
        colptr[c+1] = length(rows) + 1
    end
    # The rows are not sorted, `gram!` does not need it.
    return SparseMatrixCSC(n, size(B, 2), colptr, rows, values)
end

# `S = X' * X` as a sum over the rows of `X`. The ones that are almost dense are
# grouped to use BLAS.
function gram!(S::Matrix{T}, X::SparseMatrixCSC{T}) where {T}
    m, n = size(X)
    # Transpose `X` to access its rows, which gives sorted column indices.
    ptr = zeros(Int, m + 1)
    for i in rowvals(X)
        ptr[i+1] += 1
    end
    ptr[1] = 1
    cumsum!(ptr, ptr)
    next = ptr[1:m]
    cols, values = Vector{Int}(undef, nnz(X)), Vector{T}(undef, nnz(X))
    for c in 1:n, l in nzrange(X, c)
        i = rowvals(X)[l]
        cols[next[i]] = c
        values[next[i]] = nonzeros(X)[l]
        next[i] += 1
    end
    fill!(S, zero(T))
    dense = findall(i -> 5 * (ptr[i+1] - ptr[i]) > n, 1:m)
    for chunk in Iterators.partition(dense, 512)
        block = zeros(T, length(chunk), n)
        for (r, i) in enumerate(chunk), l in ptr[i]:(ptr[i+1]-1)
            block[r, cols[l]] = values[l]
        end
        mul!(S, block', block, one(T), one(T))
    end
    # Only the upper triangle is updated by the sparse rows.
    for i in 1:m
        range = ptr[i]:(ptr[i+1]-1)
        5 * length(range) > n && continue
        for b in range
            c, v = cols[b], values[b]
            @inbounds @simd ivdep for a in first(range):b
                S[cols[a], c] += values[a] * v
            end
        end
    end
    LinearAlgebra.copytri!(S, 'U')
    return S
end

# The preconditioner is `P = D + V * V'` where `D` is `AAAATtau` and `V` has one
# block of columns `A_i' * (U_i ⊗ Z_i)` per matrix.
# Set `t.y33 = V' * x`, up to the sign of the native Jacobian. This sign cancels
# with the one of its adjoint in `low_rank_product!`.
function low_rank_adjoint!(t::MyM, x)
    offset = 0
    for mat_idx in LRO.matrix_indices(t.model)
        i = mat_idx.value
        y22 = LRO.unsafe_jprod(t.model, x, mat_idx)
        # U is thin: preserve the cheaper right-first multiplication order.
        mul!(t.AyU[i], y22, t.Umat[i])
        mul!(t.chunk[i], t.Z[i]', t.AyU[i])
        copyto!(t.y33, offset + 1, t.chunk[i], 1, length(t.chunk[i]))
        offset += length(t.chunk[i])
    end
    return
end

# Set `t.yy2 = V * t.y33`, up to the same sign as in `low_rank_adjoint!`.
function low_rank_product!(t::MyM{T}) where {T}
    fill!(t.yy2, zero(T))
    offset = 0
    for mat_idx in LRO.matrix_indices(t.model)
        i = mat_idx.value
        n, k = size(t.Umat[i])
        fill!(t.yy[i], zero(T))
        for j in 1:k
            mul!(t.xx[i], t.Z[i], view(t.y33, (offset+1):(offset+n)))
            # Accumulate the outer product without allocating a Kronecker product.
            for col in 1:n, row in 1:n
                t.yy[i][row, col] += t.xx[i][row] * t.Umat[i][col, j]
            end
            offset += n
        end
        LRO.add_jtprod!(t.model, t.yy[i], t.yy2, mat_idx)
    end
    return
end

# Mx -= D \ (V * t.y33). The vector that is subtracted is left in `t.yyy2`.
function subtract_low_rank!(Mx, t::MyM)
    low_rank_product!(t)
    ldiv!(t.yyy2, t.AAAATtau_fact, t.yy2)
    Mx .-= t.yyy2
    return
end

# SMW formula: `y = S \ (V' * (D \ x))` with `S = I + V' * (D \ V)`, and then
# `P \ x = D \ (x - V * y)`.
function smw!(Mx, t::MyM, x)
    ldiv!(t.AAAAinvx, t.AAAATtau_fact, x)
    low_rank_adjoint!(t, t.AAAAinvx)
    ldiv!(t.cholS, t.y33)
    copyto!(t.y, t.y33)
    copyto!(Mx, t.AAAAinvx)
    subtract_low_rank!(Mx, t)
    return
end

# `Mx` is the scaled residual, and `y` the solution, of a least squares problem
# whose normal equations have the matrix `S`. When `S` is ill-conditioned, `Mx`
# is much smaller than the terms of the difference that defines it, so its
# relative error is large. The exact solution satisfies `y = V' * Mx`. Unlike
# `x - P * Mx`, the residual of this equation is accurate, so it can be used to
# correct `y` and `Mx`.
function correct_smw!(Mx, t::MyM)
    low_rank_adjoint!(t, Mx)
    t.y33 .-= t.y
    ldiv!(t.cholS, t.y33)
    t.y .+= t.y33
    subtract_low_rank!(Mx, t)
    return
end

function (t::MyM)(Mx::Vector{T}, x::Vector{T}) where {T}
    smw!(Mx, t, x)
    for _ in 1:t.corrections
        correct_smw!(Mx, t)
    end
    return Mx
end

set_corrections!(::Any, x, Mx) = nothing

# Choose the number of corrections as the one needed for `V * V' * x`, where `x`
# is the right-hand side of the linear system, as the cancellation occurs in the
# range of `V`. The number is then the same in every CG iteration, so that the
# preconditioner is a linear operator. Relative errors well below one already
# slow down CG, hence the tolerance. `Mx` is overwritten.
function set_corrections!(t::MyM{T}, x, Mx) where {T}
    t.corrections = 0
    isempty(t.y) && return
    low_rank_adjoint!(t, x)
    low_rank_product!(t)
    smw!(Mx, t, t.yy2)
    previous = T(Inf)
    for k in 0:MAX_CORRECTIONS
        correct_smw!(Mx, t)
        # Relative error after `k` corrections
        change = norm(t.yyy2) / norm(Mx)
        if !(change < previous)
            # The corrections stagnate or diverge. Only keep them if they help.
            t.corrections = previous < 0.01 ? k - 1 : 0
            return
        end
        t.corrections = k
        change <= 10 * sqrt(eps(T)) && return
        previous = change
    end
    return
end

end #module
