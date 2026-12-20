"""Order-2 moment relaxations of

    min f(x)   s.t.   g_k(x) >= 0,  k = 1, ..., K

with one moment matrix and one localizing matrix per constraint. At an optimal
`x`, the localizing matrix of `g_k` has rank one if `g_k(x) > 0` and it is zero
if `g_k` is active. To try larger problems:

    include("examples/ex_localizing.jl")
    solve_relaxation(box_problem(10)...; kit = 1, erank = 5, erank_tol = 10)
    solve_relaxation(ball_problem(10)...; kit = 1, erank = 5, erank_tol = 10)
"""

using JuMP, LinearAlgebra, Random, Test
import Dualization
import Loraine

# A quadratic polynomial `x'Qx + c'x + d`
struct Quadratic
    Q::Matrix{Float64}
    c::Vector{Float64}
    d::Float64
end
(p::Quadratic)(x) = dot(x, p.Q, x) + dot(p.c, x) + p.d

function random_objective(rng, n)
    return Quadratic(Symmetric(randn(rng, n, n)), randn(rng, n), 0.0)
end

# Box `[-1, 1]^n`: most constraints are active.
function box_problem(n; seed = 1)
    f = random_objective(MersenneTwister(seed), n)
    e(k) = [i == k ? 1.0 : 0.0 for i in 1:n]
    return f, [Quadratic(-diagm(e(k)), zeros(n), 1.0) for k in 1:n]
end

# Unit ball and `n - 1` random half-spaces: most constraints are not active.
function ball_problem(n; seed = 1, distance = 0.3)
    rng = MersenneTwister(seed)
    f = random_objective(rng, n)
    ball = Quadratic(-Matrix(1.0I, n, n), zeros(n), 1.0)
    planes = map(1:(n-1)) do _
        return Quadratic(zeros(n, n), normalize(randn(rng, n)), distance)
    end
    return f, [ball; planes]
end

function relaxation(f, g)
    n = length(f.c)
    # A monomial is the sorted list of the indices of its variables.
    linear = [Int[], ([i] for i in 1:n)...]
    quadratic = [linear; [[i, j] for j in 1:n for i in 1:j]]
    N, L = length(quadratic), length(linear)

    # With `dual_optimizer`, these matrices are the primal `X` of Loraine,
    # which is the one that its preconditioner expects to have low rank.
    model = Model()
    @variable(model, M[1:N, 1:N], PSD)
    moment = Dict{Vector{Int},VariableRef}()
    for j in 1:N, i in 1:j
        monomial = sort([quadratic[i]; quadratic[j]])
        if haskey(moment, monomial)
            @constraint(model, M[i, j] == moment[monomial])
        else
            moment[monomial] = M[i, j]
        end
    end
    @constraint(model, moment[Int[]] == 1)

    # Moment of `p` times `monomial`
    function expectation(p, monomial = Int[])
        shifted(indices...) = moment[sort([monomial; indices...])]
        return p.d * shifted() +
               sum(p.c[i] * shifted(i) for i in 1:n) +
               sum(p.Q[i, j] * shifted(i, j) for i in 1:n, j in 1:n)
    end
    for p in g
        localizing = @variable(model, [1:L, 1:L], PSD)
        for j in 1:L, i in 1:j
            monomial = sort([linear[i]; linear[j]])
            @constraint(model, localizing[i, j] == expectation(p, monomial))
        end
    end
    @objective(model, Min, expectation(f))
    return model, [moment[[i]] for i in 1:n]
end

function solve_relaxation(f, g; options...)
    model, x = relaxation(f, g)
    set_optimizer(model, Dualization.dual_optimizer(Loraine.Optimizer))
    set_attribute(model, "eDIMACS", 1e-6)
    set_attribute(model, "initpoint", 1)
    for (name, value) in options
        set_attribute(model, string(name), value)
    end
    optimize!(model)
    xval = value.(x)
    println("lower bound        : ", objective_value(model))
    println("f at first moments : ", f(xval))
    println("constraint values  : ", round.([p(xval) for p in g], digits = 4))
    return model, xval
end

# Direct solver, then CG with the rank of each matrix chosen automatically.
for problem in (box_problem, ball_problem),
    options in ((kit = 0,), (kit = 1, erank = 5, erank_tol = 10))

    f, g = problem(4)
    model, x = solve_relaxation(f, g; options...)
    @test termination_status(model) == MOI.OPTIMAL
    # The relaxation is exact: the bound is attained at a feasible point.
    @test all(p(x) >= -1e-3 for p in g)
    @test f(x) ≈ objective_value(model) atol = 1e-3
end
