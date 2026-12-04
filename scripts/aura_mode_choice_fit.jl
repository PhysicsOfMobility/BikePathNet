using DrWatson
@quickactivate :BikePathNet
using Setfield
using JSON
using Serde

city = "Dresden"
save = "dd_aura"

mode_names = ["Fuß", "Rad", "ÖV", "MIV"]
traveler_types = 4 # walk, bike, PT, car
reference_mode = 4 # car
mode_id_mapping = Dict(1 => "Fuß", 2 => "Rad", 3 => "ÖV", 4 => "MIV")

demand_zones = 617

beta_len = -0.074

params = Dict()
params["bike_speeds"] = [0, 17, 0, 0, 17] ./ 3.6
params["walk_speeds"] = [4.5, 0, 4.5, 0, 4.5] ./3.6
params["car_speeds"] = [0, 0, 0, 24, 0] ./3.6
params["pre_pt_bike"] = [false, true, false, true, true]
params["post_pt_bike"] = [false, true, false, true, true]
params["bike_infrastructure_impact"] = Dict{Int,Vector{Float64}}([
    (2, [0.0, 0.021, 0.0, 0.0, 0.021] ./ beta_len),  # path
    (1, [0.0, 0.007, 0.0, 0.0, 0.001] ./ beta_len),  # lane
    (0, [0.0, 0.0, 0.0, 0.0, 0.0] ./ beta_len),      # none
    ])
params["slope_penalty"] = Dict([
    (0.10, [0.0, -0.106, 0.0, 0.0, -0.106] ./ beta_len),
    (0.06, [0.0, -0.035, 0.0, 0.0, -0.035] ./ beta_len),
    (0.02, [0.0, 0.0012, 0.0, 0.0,  0.0012] ./ beta_len),
    (0.0, [0.0, 0.0, 0.0, 0.0, 0.0] ./ beta_len)
    ])
params["speed_limit_impact"] = Dict{Int,Vector{Float64}}([
    (30, [0.0, 0.009, 0.0, 0.0, 0.009] ./ beta_len),
    ])
params["intersection_penalty"] = Dict{Int,Vector{Float64}}([
    (2, [0, 10, 0, 0, 0]),
    (1, [0, 30, 0, 0, 0]),
    (0, [0, 60, 0, 0, 0])
    ])
params["bike_sharing_start"] = Dict{Int,Vector{Float64}}([
    (2, [0, 0, 0, 0, 10]),
    (1, [0, 0, 0, 0, 60]),
    (0, [0, 0, 0, 0, Inf])
    ])
params["bike_sharing_end"] = Dict{Int,Vector{Float64}}([
    (2, [0, 0, 0, 0, 0]),
    (1, [0, 0, 0, 0, 0]),
    (0, [0, 0, 0, 0, Inf])
    ])
params["bike"] = [false, true, false, false, true]
params["bike_sharing"] = [false, false, false, false, true]
params["car"] = [false, false, false, true, false]
params["public_transport"] = [false, false, true, false, false]


travelers = BikePathNet.Traveler[]
for i in 1:traveler_types
    push!(travelers, BikePathNet.Traveler(
        id=i,
        mode=i,
        fraction=1.0,
        bike_speed=params["bike_speeds"][i],
        walk_speed=params["walk_speeds"][i],
        car_speed=params["car_speeds"][i],
        pre_pt_bike=params["pre_pt_bike"][i],
        post_pt_bike=params["post_pt_bike"][i],
        car_traffic_impact=Dict([(:large, 0.0), (:medium, 0.0), (:small, 0.0)]),
        bike_infrastructure_impact=Dict(k => v[i] for (k, v) in params["bike_infrastructure_impact"]),
        speed_limit_impact=Dict(k => v[i] for (k, v) in params["speed_limit_impact"]),
        slope_penalty=Dict(k => v[i] for (k, v) in params["slope_penalty"]),
        intersection_penalty=Dict(k => v[i] for (k, v) in params["intersection_penalty"]),
        bike_sharing_start=Dict(k => v[i] for (k, v) in params["bike_sharing_start"]),
        bike_sharing_end=Dict(k => v[i] for (k, v) in params["bike_sharing_end"]),
        bike=params["bike"][i],
        bike_sharing=params["bike_sharing"][i],
        car=params["car"][i],
        public_transport=params["public_transport"][i],
    ))
end

config = BikePathNet.AlgorithmConfig(
    buildup=false,
    use_existing_infrastructure=true,
    add_exinf_edges=Dict((-1, -1) => 0),
    add_exinf_nodes=Dict(-1 => (0, 0)),
    use_blocked_infrastructure=true,
    add_blocked_edges=[(-1, -1)],
    add_blocked_nodes=[-1],
    built_from_scratch=false,
    save_edge_loads=false,
    load_domain=:edges,
    minmode=BikePathNet.PureCyclists(),
    check_load=true,
    reference_mode=4,
    )
experiment = BikePathNet.Experiment(
    save=save,
    city_name=city,
    algorithm_config=config,
    travelers=travelers,
    trip_type=BikePathNet.Trip,
    graph_type=BikePathNet.Graph,
    graph_file=["input", save, "$(save)_complete.graphml"],
    trips_file=["raw", save, "$(save)_base_demand_for_fit.json"],
    output_file=["raw", save, "$(save)_base_travel_times.json"],
    log_file=["logs", "$(save)_mode_choice_fit.log"],
    )

base_time_experiment_file = datadir("raw", save, "$(save)_base_times_params.json")
BikePathNet.save_experiment(base_time_experiment_file, experiment)
#BikePathNet.calculate_base_times(base_time_experiment_file)
base_travel_time_sheets = ["raw", save, "$(save)_Reisezeitmatrizen.xlsx"]
"""BikePathNet.build_travel_time_matrix(
    datadir(experiment.output_file...), 
    datadir("raw", save, "$(save)_demand_rows_columns.json"),
    datadir(base_travel_time_sheets...);
    mode_id_mapping = mode_id_mapping,
    )"""

opt_experiment = BikePathNet.Experiment(
    save=save,
    city_name=city,
    algorithm_config=config,
    travelers=travelers,
    trip_type=BikePathNet.Trip,
    graph_type=BikePathNet.Graph,
    graph_file=["input", save, "$(save)_complete.graphml"],
    trips_file=["raw", save, "$(save)_base_demand_for_fit.json"],
    output_file=["raw", save, "$(save)_opt_travel_times.json"],
    log_file=["logs", "$(save)_mode_choice_fit.log"],
    )

opt_time_experiment_file = datadir("input", save, "$(save)_optimal_times_params.json")
BikePathNet.save_experiment(opt_time_experiment_file, opt_experiment)
#BikePathNet.calculate_optimal_times(opt_time_experiment_file)
opt_travel_time_sheets = ["raw", save, "$(save)_Reisezeitmatrizen_optimal.xlsx"]
"""BikePathNet.build_travel_time_matrix(
    datadir(opt_experiment.output_file...), 
    datadir("raw", save, "$(save)_demand_rows_columns.json"),
    datadir(opt_travel_time_sheets...);
    mode_id_mapping = mode_id_mapping,
    )"""


demand_sheets = datadir("raw", save, "$(save)_Nachfragematrizen.xlsx")
distance_sheets = datadir("raw", save, "$(save)_Distanzmatrizen.xlsx")

fit_configuration = FitConfiguration(
    save=save,
    optimizer_settings=OptimizerSettings(),
    ridge=0.0,
    reference_mode=reference_mode,
    mode_names=mode_names,
    compute_analysis_report=false,
    compute_vcov=true,
    verify_hessian=false,
    number_of_demand_zones=demand_zones,
    travel_time_file=base_travel_time_sheets,
    demand_file=["raw", save, "$(save)_Nachfragematrizen.xlsx"],
    distances_file=["raw", save, "$(save)_Distanzmatrizen.xlsx"],
    output_dir=["raw", save],
    report_dir=["raw", save, "fit_report"],
    log_file=["logs", "$(save)_mode_choice_fit.log"],
)
fit_configuration_file = datadir("raw", save, "$(save)_fit_params.json")
BikePathNet.save_fit_configuration(fit_configuration_file, fit_configuration)
fit_results_basic = BikePathNet.fit_basic_model(fit_configuration_file)
fit_results = BikePathNet.fit_advanced_model(fit_configuration_file)

basic_mode_choice_parameter_file = datadir("raw", save, "$(save)_basic_mode_choice_parameter.json")
BikePathNet.save_mode_choice_parameters(basic_mode_choice_parameter_file, fit_results_basic.parameters)

mode_choice_parameter_file = datadir("raw", save, "$(save)_advanced_mode_choice_parameter.json")
BikePathNet.save_mode_choice_parameters(mode_choice_parameter_file, fit_results.parameters)

variable_demand_file = datadir("input", save, "$(save)_demand.json")
#BikePathNet.build_variable_demand(mode_choice_parameter_file, datadir(experiment.trips_file...), variable_demand_file; mode_choice_model=BikePathNet.AdvancedModeChoiceParameters)