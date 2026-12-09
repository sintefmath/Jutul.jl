module LBFGS
export unit_box_bfgs, optimize_bound_constrained
using Printf, SparseArrays, Polynomials, LinearAlgebra
import ..Jutul
import ..Jutul: DEFAULT_OPTIMIZATION_TOLERANCES, optimization_absolute_tolerance, optimization_converged
include("types.jl")
include("limited_memory_hessian.jl")
include("limited_memory_hessian_legacy.jl")
include("constrained_optimizer.jl")
include("bound_constrained_optimizer.jl")
include("inexact_line_search.jl")
end
