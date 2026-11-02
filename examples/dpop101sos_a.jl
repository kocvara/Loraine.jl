
# y2(1 − x2)2 + x2(1 − y2)2 + x2y2(x2 + y2 − 2)2 

using LinearAlgebra, DynamicPolynomials
using JuMP
using CSDP
using Loraine
using SumOfSquares
using MultiFloats
using Printf

loraine = Loraine.Optimizer{Float64x4}
import Dualization
dual_loraine = Dualization.dual_optimizer(loraine)
solver = optimizer_with_attributes(dual_loraine, MOI.Silent() => false)

# solver = optimizer_with_attributes(CSDP.Optimizer, MOI.Silent() => false)

model = SOSModel(solver)
set_attribute(model, "initpoint", 1)
set_attribute(model, "eDIMACS", 1e-20)
set_attribute(model, "maxit", 300)

@polyvar x y

k = 5
epsi = 1/(2^(k - 1))
# epsi = 1/sqrt(2)+1e-3

xe = x / epsi
ye = y / epsi
Meps =  xe^4 * ye^2 + xe^2 * ye^4 + 1 - 3 * xe^2 * ye^2
p = Meps
g1 = 1 - x^2 - y^2
S = @set g1 >= 0
d = 10

@variable(model, α)
@objective(model, Max, α)
@constraint(model, c1, p >= α, domain = S, maxdegree = 2*d)
optimize!(model)

solution_summary(model)

# --- effective condition number ---
# Filters out numerically-zero eigenvalues (rank-deficiency at the optimum
# is expected/generic for SOS relaxations) before taking the ratio, so the
# result reflects conditioning on the matrix's effective range space
# rather than being dominated by ~0 (or slightly negative) noise eigenvalues.
function effective_cond(M::AbstractMatrix; reltol = 1e-15)
    ev = eigvals(Symmetric(Matrix(M)))
    λmax = maximum(abs, ev)
    sig = filter(λ -> λ > reltol * λmax, ev)
    isempty(sig) && return Inf
    return maximum(sig) / minimum(sig)
end

Q = gram_matrix(c1).Q
evQ = eigvals(Symmetric(Matrix(Q)))
# println("Gram matrix eigenvalues: ", evQ)
println("Gram matrix effective condition number: ", effective_cond(Q))

ν = moment_matrix(c1)
evν = eigvals(Symmetric(Matrix(ν.Q)))
# println("Moment matrix eigenvalues: ", evν)
println("Moment matrix effective condition number: ", effective_cond(ν.Q))

println("Effective condition number: ", @sprintf("%.2e", effective_cond(ν.Q) * effective_cond(Q)))
println("Effective ratio:            ", @sprintf("%.2e", effective_cond(ν.Q) / effective_cond(Q)))


# --- BHC condition number estimate ---
# beta = min_j min(beta_LI, beta_SC, beta_SO), kappa_BHC = 1/beta, where for
# each minimiser x_j (atom of the moment matrix):
#   beta_LI = s_min of normalised active-constraint Jacobian      (LICQ)
#   beta_SC = min lambda_i*|grad g_i| / (deg^2 |f|), lambda_i = sigma_i(x_j)  (strict compl.)
#   beta_SO = lambda_min(Z' Hess L Z) / (deg^4 |f|)                (SOSC)
# |f| = l1 coefficient norm of f - f_k; assumes K inside [-1,1]^n.
const MP = DynamicPolynomials.MultivariatePolynomials
vars = [x, y]
gs   = [g1]                # inequalities of S, in the same order as S
nv, m = length(vars), length(gs)
τ    = 1e-6                # relative numerical-zero threshold

evalp(q, xv)    = Float64(q(vars => xv))
gradp(q, xv)    = [evalp(differentiate(q, v), xv) for v in vars]
hessp(q, xv)    = [evalp(differentiate(differentiate(q, a), b), xv) for a in vars, b in vars]
vmon(mons, xv)  = [evalp(mm, xv) for mm in mons]
Dvmon(mons, xv) = [evalp(differentiate(mm, v), xv) for mm in mons, v in vars]
basisp(G)       = [MP.polynomial(b) for b in G.basis]     # Gram basis as polynomials
sosp(G)         = (b = basisp(G); sum(b .* (Matrix(G.Q) * b)))

fk    = value(α)
G0    = gram_matrix(c1);  mons0 = basisp(G0);  Q0 = Matrix(G0.Q)
Gs    = lagrangian_multipliers(c1)          # sigma_i, same order as gs
nf    = sum(abs, coefficients(p - fk))
deg   = maxdegree(p)
ρcert = sum(abs, coefficients(p - fk - sosp(G0) - sum(sosp(Gs[i]) * gs[i] for i in 1:m)))

# Newton steps on the KKT system (grad f - J'λ = 0, g_A = 0) to polish an atom
function polish(xv; iters = 2)
    for _ in 1:iters
        A  = [i for i in 1:m if abs(evalp(gs[i], xv)) ≤ τ]
        J  = isempty(A) ? zeros(0, nv) : reduce(vcat, [gradp(gs[i], xv)' for i in A])
        λ  = isempty(A) ? Float64[] : J' \ gradp(p, xv)
        HL = hessp(p, xv) - sum((λ[t] * hessp(gs[A[t]], xv) for t in eachindex(A)); init = zeros(nv, nv))
        r  = [gradp(p, xv) - J' * λ; Float64[evalp(gs[i], xv) for i in A]]
        δ  = -([HL -J'; J zeros(length(A), length(A))] \ r)
        xv = xv + δ[1:nv]
    end
    return xv
end

# atoms = atomic_measure(ν, τ)
const MM = SumOfSquares.MultivariateMoments
# rank check whose elimination tolerance never drops below `floor`
struct FlooredRankTol{C<:MM.RankCheck,T} <: MM.RankCheck
    check::C
    floor::T
end
MM.rank_from_singular_values(σ, c::FlooredRankTol) = MM.rank_from_singular_values(σ, c.check)
MM.accuracy(σ::Vector, r, c::FlooredRankTol) = max(MM.accuracy(σ, r, c.check), c.floor)
atoms = atomic_measure(ν, MM.LeadingRelativeRankTol(τ), MM.FlatExtension())
if atoms === nothing
    println("BHC: atom extraction failed (no flat extension at ranktol = $τ)")
else
    X  = [polish(Float64.(a.center)) for a in atoms.atoms]
    δx = maximum(norm(Float64.(a.center) - X[j]) for (j, a) in enumerate(atoms.atoms))
    r  = length(X)
    sν = svdvals(Matrix(ν.Q))
    @printf("\nBHC: r = %d atoms, rank gap s_{r+1}/s_r = %.2e, polish |δx| = %.2e\n",
            r, r < length(sν) ? sν[r+1] / sν[r] : 0.0, δx)

    W     = reduce(hcat, [vmon(mons0, xj) for xj in X])
    Uw    = Matrix(qr(W).Q)[:, 1:r]
    Pperp = I - Uw * Uw'
    λQ    = eigvals(Symmetric(Q0))
    λr1   = r < length(λQ) ? λQ[r+1] : 0.0
    @printf("BHC: rank Q0 = %d (N - r = %d), λ_{r+1}(Q0) = %.2e, |f| = %.3e, ρcert = %.2e\n",
            count(>(τ * maximum(λQ)), λQ), length(λQ) - r, λr1, nf, ρcert)

    β = Inf
    @printf("%4s %10s %10s %10s %10s %10s %10s %10s\n",
            "j", "βLI", "βSC", "λmin Hdir", "λmin Hgram", "2λγ²", "βSO", "|Q0 v|")
    for (j, xj) in enumerate(X)
        A  = [i for i in 1:m if abs(evalp(gs[i], xj)) ≤ τ]
        J  = isempty(A) ? zeros(0, nv) :
             reduce(vcat, [gradp(gs[i], xj)' / norm(gradp(gs[i], xj)) for i in A])
        Z  = svd(J, full = true).V[:, length(A)+1:end]
        βLI = isempty(A) ? Inf : minimum(svdvals(J))
        λm = [(v = vmon(basisp(Gs[i]), xj); dot(v, Matrix(Gs[i].Q) * v)) for i in A]
        βSC = isempty(A) ? Inf :
              minimum(λm .* [norm(gradp(gs[i], xj)) for i in A]) / (deg^2 * nf)
        Hdir = Z' * (hessp(p, xj) -
               sum((λm[t] * hessp(gs[A[t]], xj) for t in eachindex(A)); init = zeros(nv, nv))) * Z
        D0 = Dvmon(mons0, xj)
        Hgram = 2 * Z' * (D0' * Q0 * D0 +
                sum((evalp(gs[i], xj) * Dvmon(basisp(Gs[i]), xj)' * Matrix(Gs[i].Q) *
                     Dvmon(basisp(Gs[i]), xj) for i in setdiff(1:m, A)); init = zeros(nv, nv))) * Z
        λH  = eigmin(Symmetric(Hdir))
        βSO = λH / (deg^4 * nf)
        γ   = minimum(svdvals(Pperp * D0 * Z))
        v0  = vmon(mons0, xj)
        @printf("%4d %10.2e %10.2e %10.2e %10.2e %10.2e %10.2e %10.2e\n", j, βLI, βSC, λH,
                eigmin(Symmetric(Hgram)), 2λr1 * γ^2, βSO, norm(Q0 * v0) / (norm(Q0) * norm(v0)))
        global β = min(β, βLI, βSC, βSO)
    end
    εH = deg^4 * ρcert + deg^6 * nf * δx       # Hessian error budget
    @printf("BHC: β = %.3e, κ_BHC = %.3e  (Hessian error budget εH = %.2e)\n", β, 1 / β, εH)
end