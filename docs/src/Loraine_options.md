# Options

The list of Loraine options (default values are in the [bracket]):
```julia
kit             # kit = 0 for direct solver; kit = 1 for CG [0]
tol_cg          # initial tolerance for CG solver [1.0e-2]
tol_cg_up       # tolerance update [0.5]
tol_cg_min      # minimal tolerance for CG solver [1.0e-6]
eDIMACS         # epsilon for DIMACS error stopping criterion [1.0e-5]
preconditioner  # 0...no; 1...H_alpha; 2...H_beta; 4...hybrid [1]
erank           # estimated rank, or a vector with one rank per matrix [1]
erank_tol       # if positive, choose the rank of each matrix, with erank as maximum [0.0]
aamat           # 0..A^TA; 1..diag(A^TA); 2..identity [2]
scaling         # 1..scale the matrices to coefficients of similar size; 0..no scaling [0]
verb            # 2..full output; 1..short output; 0..no output [1]
initpoint       # 0..Loraine heuristics, 1..SDPT3-like heuristics [0]
timing          # 1..yes, 0..no
maxit           # maximal number of global iterations [200]
```

The data matrices treated as dense when computing the Schur complement
matrix are chosen with the `"dense_condition"` option of
`LowRankOpt.Optimizer`, see the docstring of
`LowRankOpt.default_dense_condition`.

## Comments

- `eDIMACS` is checked against the maximum of [DIMACS errors](https://plato.asu.edu/dimacs/node3.html), measuring (weighted) primal and dual infeasibility, complementary slackness and duality gap.  
    - for the direct solver (`kit = 0`), value about `1e-7` should give a similar precision as default MOSEK
    - for the iterative solver (`kit = 1`), `eDIMACS` may need to be increased to `1e-6` or even `1e-5` to guarantee convergence of Loraine.
    - for the iterative solver (`kit = 1`), `tol_cg_min` should always be smaller than or equal to `eDIMACS`
    - for the iterative solver (`kit = 1`), CG may use a smaller tolerance than `tol_cg` and `tol_cg_min`, so that its residual stays small compared to the current DIMACS error and does not keep the primal infeasibility above `eDIMACS`
    - if the linear system cannot be solved, i.e., the Schur complement matrix cannot be made positive definite (`kit = 0`) or CG fails even without preconditioner (`kit = 1`), Loraine stops with the termination status `INTERRUPTED` and returns the last iterate, which does not satisfy `eDIMACS` in general. With `kit = 0`, the status is `DUAL_INFEASIBLE` instead if the last iterate shows that the problem is unbounded

- `preconditioner`
    - **per CG iteration**, 0 is faster (lower complexity) than 2 which is faster than 1
    - **as a preconditioner**, 1 is better than 2 is better than 0, in the sense of CG iterations needed to solve the linear system
    - some  SDP problems are "easy", meaning that CG always converges without preconditioner (i.e., `preconditioner = 0'), so it's always worth trying this option
    - hybrid (`preconditioner = 4`) starts with (cheaper) `H_beta` and once it gets into difficulties, switches to `H_alpha`

- `erank` (only used when `kit = 1` and `preconditioner > 0`)
    - if you are not sure what the actual rank of the solution is, **always choose** `erank = 1`; with inreasing value of `erank`, the complexity of the preconditioner grows and the whole code could be slower, despite needing fewer CG iterations
    - only if you are sure about the rank of the solution, set `erank` to this value (but you should always compare it to `erank = 1`)

    - for problems with several matrices of different ranks, such as moment relaxations with localizing matrices, `erank` can be a vector with one rank per matrix, in the order of the matrix sizes printed by Loraine, e.g. `[1, 0, 3]`. A rank of 0 leaves a matrix out of the low-rank part of the preconditioner

- `erank_tol` (only used when `kit = 1` and `preconditioner` is 1, or 4 after its switch to 1)
    - if positive, the rank used for each matrix is, at each iteration, the number of eigenvalues of its scaling matrix larger than `erank_tol` times the smallest one, but at most `erank`; `10` is a reasonable value
    - the preconditioner factorizes a matrix of order `sum(n_i * rank_i)`, where `n_i` are the matrix sizes; if this exceeds the number of variables, the direct solver is cheaper, so do not set `erank` too large

- `scaling`
    - recommended with `kit = 1` for problems with several matrices whose coefficients have different sizes, such as moment relaxations with localizing matrices: it can reduce the number of CG iterations several times, and the result no longer depends on the factor by which a constraint `g(x) >= 0` is multiplied
    - it has no effect on problems with one matrix, and may need more CG iterations for other problems
    - the solution, multipliers and objective are those of the original problem, but the iterations, including the errors compared to `eDIMACS`, are those of the scaled one

- `timing` is not used when Loraine is called from JuMP

- `aamat`: `1` may need fewer CG iterations than the default `2` for moment relaxations, but many more for other problems

- `tol_cg, tol_cg_up`: it is not recommended to change values of these options, unless you really want to

## Moment relaxations with localizing matrices

The choice between the direct solver and CG depends on the formulation and on whether the polynomial constraints `g(x) >= 0` are active (binding) at the solution. The formulations below are those of [arXiv:2412.19776](https://arxiv.org/abs/2412.19776), with localizing matrices added:

- **moment formulation**, equation (6): the variables are the moments. It has fewer variables and suits the direct solver.
- **Gram matrix formulation**, equation (11): the variables are the entries of the Gram matrices, and the linear constraints are replaced by an ``\ell_1`` penalty. It has many more variables, but each of them appears in one matrix only, which suits CG. Do not use `kit = 0` here for larger problems, as the Schur complement matrix may not fit in memory.

Recommended choice:

- **no constraint is active at the solution, and the moment matrix has low rank**: CG with the Gram matrix formulation and
  ```julia
  kit = 1
  preconditioner = 1
  erank = 5
  erank_tol = 10
  scaling = 1
  ```
- **some constraint is active at the solution**: the direct solver (`kit = 0`) with the moment formulation. In the middle iterations, the scaling matrix of the moment matrix can have many large eigenvalues even if the solution has low rank. The preconditioner is then not effective, and CG is slow or fails. A larger `erank` reduces the number of CG iterations but did not make CG faster than the direct solver in our tests.

If you do not know whether a constraint is active, start with CG and watch the number of CG iterations: if it grows to many hundreds in one iteration of Loraine while the DIMACS error is still large, switch to the direct solver.

As an example, these are times for second-order relaxations of random binary quadratic problems with 25 variables, where no added constraint is active at the solution:

| Added constraints | CG, Gram matrix formulation | Direct, moment formulation |
|:------------------|----------------------------:|---------------------------:|
| 1                 | 25 s                        | 211 s                      |
| 3                 | 45 s                        | 179 s                      |
