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
get_solver_return,
default_retraction_method,
default_vector_transport_method,
DirectionUpdateRuleStorage,
ManifoldDefaultsFactory


include("heavy_ball_plan.jl")
include("heavy_ball_descent.jl")
include("coefficients.jl")
