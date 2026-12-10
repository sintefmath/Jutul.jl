module ConvergenceMonitors

using Jutul
using LinearAlgebra

export ConvergenceMonitorCuttingCriterion
export compute_distance
export set_convergence_monitor_cutting_criterion!
export set_convergence_monitor_relaxation!
export optimize_convergence_monitor
export convergence_monitor_arguments

# Default parameters shared by the cutting criterion and the post-processing
# functions. Lower bound on the number of remaining iterations used for the
# target contraction factor
const DEFAULT_ITERATION_BUFFER = 2
# Absolute tolerance on the distances for detecting oscillations
const DEFAULT_OSCILLATION_TOL = 1.0e-6

include("cutting_criterions.jl")
include("distance_functions.jl")
include("contraction_factors.jl")
include("convergence_monitors.jl")
include("relaxation.jl")
include("utils.jl")
include("parameter_optimization.jl")

end
