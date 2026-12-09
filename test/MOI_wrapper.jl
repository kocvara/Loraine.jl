using Test
import MathOptInterface as MOI
import Loraine
using JuMP

function tests()
    optimizer = Loraine.Optimizer()
    # MOI.set(optimizer, MOI.RawOptimizerAttribute("eDIMACS"), 1e-6) # comment this to enable output
    MOI.set(optimizer, MOI.Silent(), false) # comment this to enable output
    bridged = MOI.instantiate(Loraine.Optimizer, with_bridge_type = Float64)
    # Fix for `Unable to query the dual of a variable bound that was reformulated using `ZerosBridge`.
    MOI.Bridges.remove_bridge(
        bridged,
        MOI.Bridges.Variable.ZerosBridge{Float64},
    )
    model = MOI.Utilities.CachingOptimizer(
        MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}()),
        bridged,
    )
    # MOI.set(model, MOI.RawOptimizerAttribute("eDIMACS"), 1e-5)
    MOI.set(model, MOI.RawOptimizerAttribute("kit"), 0)
    MOI.set(model, MOI.RawOptimizerAttribute("initpoint"), 1)
    MOI.set(model, MOI.Silent(), true) # comment this to enable output
    config = MOI.Test.Config(
        atol = 1e-2,
        exclude = Any[
            MOI.ConstraintBasisStatus,
            MOI.VariableBasisStatus,
            MOI.ConstraintName,
            MOI.VariableName,
            MOI.ObjectiveBound,
            MOI.SolverVersion,
        ],
    )
    MOI.Test.runtests(
        model,
        config,
        exclude = [
            # No constraints
            r"test_solve_TerminationStatus_DUAL_INFEASIBLE$",
            r"test_attribute_SolveTimeSec$",
            r"test_attribute_RawStatusString$",
            r"test_objective_ObjectiveFunction_blank$",
            # No variables: the `NLPModelMeta` of `LowRankOpt.Model` requires
            # `nvar >= 1` so `copy_to` errors with "Nonsensical dimensions".
            r"test_conic_empty_matrix$",

            # Warning: too many regularizations of H, giving up
            r"test_linear_transform$",
        ],
    )
    return
end

@testset "MOI tests" begin
    tests()
end

@testset "BarrierIterations" begin
    # min 2 X₁₂ s.t. diag(X) = 1, X ⪰ 0  (optimal X₁₂ = -1)
    model = Model(Loraine.Optimizer)
    set_silent(model)
    @variable(model, X[1:2, 1:2] in PSDCone())
    @constraint(model, X[1, 1] == 1)
    @constraint(model, X[2, 2] == 1)
    @objective(model, Min, 2 * X[1, 2])
    optimize!(model)
    @test termination_status(model) == MOI.OPTIMAL
    iters = MOI.get(model, MOI.BarrierIterations())
    @test iters isa Integer
    @test 0 < iters <= 100 # solver default `maxit`
end
