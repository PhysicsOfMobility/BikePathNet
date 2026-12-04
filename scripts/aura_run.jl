using DrWatson
@quickactivate :BikePathNet
using Setfield
using JSON
using Serde

city = "Dresden"
base_load = "dd_aura"
base_save = "dd_aura"

traveler_types = 4 # walk, bike, PT, MIV
reference_mode = 4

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
            load_domain=:edges,     # :edges or :nodes
            minmode=BikePathNet.PureCyclists(),
            check_load=true,
            reference_mode=reference_mode,
        )
experiment = BikePathNet.Experiment(
        save=base_save,
        city_name=city,
        algorithm_config=config,
        travelers=travelers,
        graph_type=BikePathNet.Graph,
        trip_type=BikePathNet.VariableTrip,
        graph_file=["input", base_load, "$(base_load)_complete.graphml"],
        trips_file=["input", base_load, "$(base_load)_demand.json"],
        output_file=["output", base_save, "$(base_save)_optimal_times.json"],
        log_file=["logs", "$(base_save).log"],
    )

base_time_experiment_file = datadir("input", base_save, "$(base_save)_base_times_params.json")
#BikePathNet.save_experiment(base_time_experiment_file, experiment)
#BikePathNet.calculate_base_times(base_time_experiment_file)

optimal_time_experiment_file = datadir("input", base_save, "$(base_save)_optimal_times_params.json")
#BikePathNet.save_experiment(optimal_time_experiment_file, experiment)
#BikePathNet.calculate_optimal_times(optimal_time_experiment_file)

modes = Dict(
    #"000" => (BikePathNet.CyclistsLengthNormed(), false),
    #"001" => (BikePathNet.CyclistsLengthNormed(), true),
    #"020" => (BikePathNet.TotalTravelTimeEstimation(), false),
    "021" => (BikePathNet.TotalTravelTimeEstimation(), true),
    #"030" => (BikePathNet.TotalTravelTimeEstimationPerLength(), false),
    #"031" => (BikePathNet.TotalTravelTimeEstimationPerLength(), true),
    #"040" => (BikePathNet.TotalTravelTimeEstimationCapped(), false),
    #"041" => (BikePathNet.TotalTravelTimeEstimationCapped(), true),
    #"050" => (BikePathNet.TotalTravelTimeEstimationCappedPerLength(), false),
    #"051" => (BikePathNet.TotalTravelTimeEstimationCappedPerLength(), true),
    )

for (mode_str, mode) in modes
    save = base_save
    load = base_load

    GC.gc()
    alg_config = BikePathNet.AlgorithmConfig(
            buildup=config.buildup,
            use_existing_infrastructure=mode[2],
            add_exinf_edges=config.add_exinf_edges,
            add_exinf_nodes=config.add_exinf_nodes,
            use_blocked_infrastructure=config.use_blocked_infrastructure,
            add_blocked_edges=config.add_blocked_edges,
            add_blocked_nodes=config.add_blocked_nodes,
            built_from_scratch=config.built_from_scratch,
            save_edge_loads=false,
            load_domain=config.load_domain,
            minmode=mode[1],
            check_load=config.check_load,
            reference_mode=config.reference_mode,
        )

    alg_experiment = BikePathNet.Experiment(
        save=experiment.save,
        city_name=experiment.city_name,
        algorithm_config=alg_config,
        travelers=experiment.travelers,
        graph_type=experiment.graph_type,
        trip_type=experiment.trip_type,
        graph_file=["input", load, "$(load)_complete.graphml"],
        trips_file=["input", load, "$(load)_demand.json"],
        output_file=["output", save, "$(save)_data_$(mode_str).json"],
        log_file=["logs", "$(save)_$(mode_str).log"],
    )
    alg_experiment_file = datadir("input", save, "$(save)_algorithm_params_$(mode_str).json")
    BikePathNet.save_experiment(alg_experiment_file, alg_experiment)
    BikePathNet.run_simulation(alg_experiment_file)

    res = load_core_algorithm_result(datadir("output", save, "$(save)_data_$(mode_str).json"))

    bp_order_file = datadir("output", save, "$(save)_order_$(mode_str).json")
    open(bp_order_file, "w") do io
        write(io, to_json(res.edited_edges))
    end
    utility_file = datadir("output", save, "$(save)_utility_$(mode_str).json")
    open(utility_file, "w") do io
        write(io, to_json(res.total_utility))
    end
    bpp_file = datadir("output", save, "$(save)_bpp_$(mode_str).json")
    open(bpp_file, "w") do io
        write(io, to_json(res.bike_path_percentage))
    end
end