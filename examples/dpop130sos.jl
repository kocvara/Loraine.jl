
# y2(1 − x2)2 + x2(1 − y2)2 + x2y2(x2 + y2 − 2)2 

using LinearAlgebra
using JuMP
using CSDP
using Loraine
using SumOfSquares
using MultiFloats
using Brisk

# loraine = Loraine.Optimizer{Float64x4}
# import Dualization
# dual_loraine = Dualization.dual_optimizer(loraine)
# solver = optimizer_with_attributes(dual_loraine, MOI.Silent() => false)

solver = optimizer_with_attributes(Brisk.Optimizer, MOI.Silent() => false)

model = SOSModel(solver)
# set_attribute(model, "initpoint", 1)
# set_attribute(model, "eDIMACS", 1e-14)
# set_attribute(model, "maxit", 300)

set_attribute(model, "prec", 100)

@polyvar x y z

k = 3
epsi = 1/(2^(k - 1))

g1 = y
g2 = z^2 - x^4 - y
g3 = z
g4 = 10 - x^2 - y^2 - z^2
p = z - 2 * epsi * x + epsi^2
S = @set g1 >= 0 && g2 >= 0 && g3 >= 0 && g4 >= 0 

d = 5

@variable(model, α)
@objective(model, Max, α)
@constraint(model, c1, p >= α, domain = S, maxdegree = 2*d)
optimize!(model)

solution_summary(model)

