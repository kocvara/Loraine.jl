# Scaling of the matrix blocks, see the `scaling` option.
#
# The problem solved is the one in `y = variables .* ỹ` whose `i`th matrix
# constraint is multiplied by `blocks[i]`. Its multiplier `X̃ᵢ` then gives
# `Xᵢ = blocks[i] * X̃ᵢ`. The objective value does not change.
struct Scaling{T}
    blocks::Vector{T}
    variables::Vector{T}
end

function _root!(parent, i)
    while parent[i] != i
        parent[i] = parent[parent[i]]
        i = parent[i]
    end
    return i
end

# Root mean square of the nonzero norms, given their squares
function _mean_norm(squares, indices)
    total = zero(eltype(squares))
    count = 0
    for i in indices
        if !iszero(squares[i])
            total += squares[i]
            count += 1
        end
    end
    return iszero(count) ? one(total) : sqrt(total / count)
end

"""
    Scaling(model::LRO.Model)

Blocks sharing a variable, directly or through other blocks, form a group.
The variables of a group have one common factor, which gives them linear
constraint coefficients of the same norm on average as in the other groups.
Each block has its own factor, which does the same for the coefficients of its
entries. For a localizing matrix of `g`, this amounts to dividing `g` by the
norm of its coefficients, whether the variables of the relaxation are the
moments or the entries of the Gram matrices.

These norms are relative to those of the largest block, so this block and its
variables do not change. A problem with one block is left as it is.
"""
function Scaling(model::LRO.Model{T}) where {T}
    J = model.jacobian # one row per constraint entry, one column per variable
    offsets = model.dim.offsets
    nblocks = LRO.num_matrices(model)
    nvar = model.meta.nvar
    row_block = zeros(Int, size(J, 1))
    for i in 1:nblocks
        row_block[(offsets[i]+1):offsets[i+1]] .= i
    end
    entry = zeros(T, size(J, 1)) # squared norm of each row
    linear = zeros(T, nvar) # squared norm of each column, linear rows only
    parent = collect(1:nblocks)
    variable_block = zeros(Int, nvar)
    for j in 1:nvar, k in nzrange(J, j)
        row = rowvals(J)[k]
        value = abs2(nonzeros(J)[k])
        entry[row] += value
        i = row_block[row]
        if iszero(i)
            linear[j] += value
        elseif iszero(variable_block[j])
            variable_block[j] = i
        elseif variable_block[j] != i
            parent[_root!(parent, i)] = _root!(parent, variable_block[j])
        end
    end
    members = [Int[] for _ in 1:nblocks]
    for j in 1:nvar
        if !iszero(variable_block[j])
            push!(members[_root!(parent, variable_block[j])], j)
        end
    end
    group_norm = [_mean_norm(linear, group) for group in members]
    # Norm of the entries of each block once its variables are scaled
    norms = map(1:nblocks) do i
        rows = (offsets[i]+1):offsets[i+1]
        return _mean_norm(entry, rows) / group_norm[_root!(parent, i)]
    end
    if iszero(nblocks)
        return Scaling{T}(T[], ones(T, nvar))
    end
    largest = argmax(model.msizes)
    reference = group_norm[_root!(parent, largest)]
    variables = map(variable_block) do i
        return iszero(i) ? one(T) : reference / group_norm[_root!(parent, i)]
    end
    return Scaling{T}(norms[largest] ./ norms, variables)
end

_scale(A::AbstractMatrix, α) = α * A
function _scale(A::LRO.Factorization, α)
    return LRO.Factorization(A.factor, map(Base.Fix1(*, α), A.scaling))
end

function _scale(A::LRO.SparseBlockCoefficients, blocks, variables)
    nzval = map(A.rowval, A.nzval, blocks) do rows, values, α
        return eltype(A.nzval)([
            _scale(value, α * variables[j]) for (j, value) in zip(rows, values)
        ])
    end
    return LRO.SparseBlockCoefficients(A.rowval, nzval, A.zeros, A.nrows)
end
function _scale(A::AbstractMatrix{<:AbstractMatrix}, blocks, variables)
    return convert(typeof(A), _scale.(A, variables .* blocks'))
end

function scale(model::LRO.Model, scaling::Scaling)
    A = map(model.A) do component
        return LRO.BlockColumns(
            component.block_ids,
            _scale(
                component.values,
                scaling.blocks[component.block_ids],
                scaling.variables,
            ),
            component.nblocks,
        )
    end
    D = Diagonal(scaling.variables)
    return LRO.Model(
        convert(typeof(model.C), _scale.(model.C, scaling.blocks)),
        A,
        D * model.b,
        model.d_lin,
        D * model.C_lin,
        model.msizes;
        d_eq = model.d_eq,
        C_eq = D * model.C_eq,
        objective_constant = model.objective_constant,
    )
end

_unscaled_solution(y, ::Nothing) = y
_unscaled_solution(y, scaling::Scaling) = scaling.variables .* y

_unscaled_multipliers(X, ::Nothing) = X
function _unscaled_multipliers(X, scaling::Scaling)
    X = LRO.VectorizedConeVector(copy(X.x), X.dim)
    for (i, α) in enumerate(scaling.blocks)
        X[LRO.MatrixIndex(i)] .*= α
    end
    return X
end
