using Manopt

import Manopt: 
maybe_wrap_variable,
maybe_unwrap_variable,
keywords_accepted,
_produce_type,
update_rule_storage_points,
update_rule_storage_vectors,
allocate_result_type,
initialize_solver!,
step_solver!,
get_gradient,
SteepestDescentCoefficientRule,
FletcherReevesCoefficientRule,
PolakRibiereCoefficientRule,
HybridCoefficientRule,
get_solver_return,
default_retraction_method,
default_vector_transport_method,
DirectionUpdateRuleStorage,
ManifoldDefaultsFactory


include("gradient_transforms.jl")
include("conjugate_gradient_plan.jl")
include("conjugate_gradient_descent.jl")
include("stepsize.jl")
include("coefficients.jl")

include("natural_transport_maps.jl")
include("natural_coefficients.jl")
include("natural_restart_rules.jl")