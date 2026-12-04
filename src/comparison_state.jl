# MARK: TotalRealDistance
"""
Container for the total real distance travelled by all travelers at a comparison state of the graph.
The distances are resolved by street type. (See [`real_distance_traveled_on`](@ref))
"""
struct TotalRealDistance
    on_all::Float64
    on_street::Float64
    on_primary::Float64
    on_secondary::Float64
    on_tertiary::Float64
    on_residential::Float64
    on_bike_path::Float64
end

"""
Create a new [`TotalRealDistance`](@ref) struct from a [`TotalRealDistances`](@ref)
struct at a specific `iteration`.
"""
function TotalRealDistance(real_distances::TotalRealDistances, iteration)
    return TotalRealDistance(
        real_distances.on_all[iteration],
        real_distances.on_street[iteration],
        real_distances.on_primary[iteration],
        real_distances.on_secondary[iteration],
        real_distances.on_tertiary[iteration],
        real_distances.on_residential[iteration],
        real_distances.on_bike_path[iteration]
    )
end

# MARK: ComparisonStateResult
"""
Result of running the [`calculate_comparison_state`](@ref) on a specific graph.
"""
struct ComparisonStateResult
    "total cost of building all bike paths in the graph"
    total_cost::Float64
    "percentage of bike paths in the graph (by length)"
    bike_path_percentage::Float64
    "total real distance travelled by all travelers, resolved by street type"
    total_real_distances_traveled::TotalRealDistance
    "total felt distance travelled by all travelers"
    total_felt_distance_traveled::Float64
    "total utility for all travelers"
    total_utility::Float64
    "number of travelers which travelled on a street without a bike path anywhere on their trip"
    number_on_street::Float64

    "edges which had bike infrstructure with the given level in the comparison state"
    edge_infra::Dict{Tuple{Int,Int},Int}
    "nodes which had bike infrstructure with the given level in the comparison state"
    node_infra::Dict{Int,Tuple{Int,Int}}
    "loads on the edges in the comparison state"
    edge_loads::Dict{Tuple{Int,Int},Float64}
end


######## serialise ComparisonStateResult #######
function Serde.SerJson.ser_value(::Type{ComparisonStateResult}, ::Val{:edge_infra}, v)
    return Dict(string(k) => v for (k, v) in v)
end
function Serde.SerJson.ser_value(::Type{ComparisonStateResult}, ::Val{:node_infra}, v)
    return Dict(string(k) => v for (k, v) in v)
end
function Serde.SerJson.ser_value(::Type{ComparisonStateResult}, ::Val{:edge_loads}, v)
    return Dict(string(k) => v for (k, v) in v)
end

###### deserialise ComparisonStateResult #######
function Serde.deser(::Type{ComparisonStateResult}, ::Type{Dict{Tuple{Int,Int},Int}}, val_dict)
    return Dict(_parse_pair(k) => Int(v) for (k, v) in val_dict)
end
function Serde.deser(::Type{ComparisonStateResult}, ::Type{Dict{Tuple{Int,Int},Tuple{Int,Int}}}, val_dict)
    return Dict(_parse_pair(k) => Int.(tuple(v...)) for (k, v) in val_dict)
end
function Serde.deser(::Type{ComparisonStateResult}, ::Type{Dict{Tuple{Int,Int},Float64}}, val_dict)
    return Dict(_parse_pair(k) => v for (k, v) in val_dict)
end


"""
Given a graph `g`, `trips`, an `algo_config`, calculates the optimal comparison state for this graph,
returning a [`ComparisonStateResult`](@ref).
The optimal comparison state is characterised by the fact that all streets have bike paths
and all penalties are set to the ideal values.
"""
function calculate_optimal_comparison_state(g, trips, algo_config, traveler_type_ids::Vector{Int}=[1])
    optimal_config = AlgorithmConfig(
        buildup=false,
        use_existing_infrastructure=false,
        add_exinf_edges=Dict((-1, -1) => 0),
        add_exinf_nodes=Dict(-1 => (0, 0)),
        use_blocked_infrastructure=false,
        add_blocked_edges=[(-1, -1)],
        add_blocked_nodes=[-1],
        built_from_scratch=false,
        save_edge_loads=false,
        load_domain=algo_config.load_domain,
        minmode=PureCyclists(),
        check_load=algo_config.check_load,
        reference_mode=algo_config.reference_mode,
    )

    travelers = unique([trip.traveler for trip_vector in values(trips) for trip in trip_vector])
    optimal_travelers = Dict([
        (t.id, Traveler(
            id=t.id,
            mode=t.mode,
            fraction=t.fraction,
            bike_speed=t.bike_speed,
            walk_speed=t.walk_speed,
            pre_pt_bike=t.pre_pt_bike,
            post_pt_bike=t.post_pt_bike,
            car_traffic_impact=t.car_traffic_impact,
            bike_infrastructure_impact=Dict([(k, minimum(values(t.bike_infrastructure_impact))) for k in keys(t.bike_infrastructure_impact)]),
            speed_limit_impact=t.speed_limit_impact,
            slope_penalty=t.slope_penalty,
            intersection_penalty=Dict([(k, 0.0) for k in keys(t.intersection_penalty)]),
            bike_sharing_start=Dict([(k, 0.0) for k in keys(t.bike_sharing_start)]),
            bike_sharing_end=Dict([(k, 0.0) for k in keys(t.bike_sharing_end)]),
            bike=t.bike,
            bike_sharing=t.bike_sharing,
            public_transport=t.public_transport,
        )
        )
        for t in travelers])

    new_trips = Dict([(trip_origin, [@set trip.traveler = optimal_travelers[trip.traveler.id] for trip in trip_vector]) for (trip_origin, trip_vector) in trips])

    start_time = now()
    @info "Calculating optimal state."
    results = calculate_comparison_state(g, new_trips, optimal_config, Dict(k => 2 for k in keys(edges(g))), Dict(k => (2, 2) for k in keys(nodes(g))), traveler_type_ids)
    @info "Finished optimal state after $(canonicalize(round(now()-start_time, Dates.Second(1))))."

    return results
end

"""
Calculates the optimal comparison state for the experiment and bike paths specified in `experiment_file`
and writing it to `output_file(experiment)`. The file is loaded with [`load_comparison_params`](@ref), 
the bike paths are ignored.
"""
function calculate_optimal_comparison_state(experiment_file::String)
    experiment_config, _ = load_comparison_params(experiment_file)

    if !isnothing(log_file(experiment_config))
        mkpath(dirname(log_file(experiment_config)))
        setup_logger(log_file(experiment_config))
    else
        setup_logger()
    end

    g = load_graph(graph_file(experiment_config), experiment_config.graph_type)
    if experiment_config.algorithm_config.load_domain == :edges
        @info "Loaded graph ($(typeof(g))) with $(nv(g)) nodes and $(ne(g)) ($(count(!e.blocked for (_, e) in edges(g))) editable) edges."
    elseif experiment_config.algorithm_config.load_domain == :nodes
        @info "Loaded graph ($(typeof(g))) with $(nv(g)) ($(count(!n.blocked for (_, n) in nodes(g))) editable) nodes and $(ne(g)) edges."
    end
    trips = load_trips(trips_file(experiment_config), experiment_config.travelers, experiment_config.trip_type)
    @info "Loaded $(sum([length(trip_vector) for trip_vector in values(trips)])) unique trips ($(typeof(first(values(trips))[1]))) between $(length(unique([station for trip_vector in values(trips) for trip in trip_vector for station in [trip.origin, trip.destination]]))) stations."

    result = calculate_optimal_comparison_state(g, trips, experiment_config.algorithm_config, [t.id for t in experiment_config.travelers])

    save_comparison_state_result(output_file(experiment_config), result)

    return result
end

"""
Given a graph `g`, `trips`, an `algo_config`, calculates the base comparison state for this graph,
returning a [`ComparisonStateResult`](@ref).
The base comparison state is characterised by the fact that no streets have bike paths.
"""
function calculate_base_comparison_state(g, trips, algo_config, traveler_type_ids::Vector{Int}=[1])
    base_config = AlgorithmConfig(
        buildup=false,
        use_existing_infrastructure=false,
        add_exinf_edges=Dict((-1, -1) => 0),
        add_exinf_nodes=Dict(-1 => (0, 0)),
        use_blocked_infrastructure=false,
        add_blocked_edges=[(-1, -1)],
        add_blocked_nodes=[-1],
        built_from_scratch=algo_config.built_from_scratch,
        save_edge_loads=false,
        load_domain=algo_config.load_domain,
        minmode=PureCyclists(),
        check_load=algo_config.check_load,
        reference_mode=algo_config.reference_mode,
    )

    start_time = now()
    @info "Calculating base state."
    results = calculate_comparison_state(g, trips, base_config, Dict(), Dict(), traveler_type_ids)
    @info "Finished base state after $(canonicalize(round(now()-start_time, Dates.Second(1))))."

    return results
end

"""
Calculates the base comparison state for the experiment and bike paths specified in `experiment_file`
and writing it to `output_file(experiment)`. The file is loaded with [`load_comparison_params`](@ref), 
the bike paths are ignored.
"""
function calculate_base_comparison_state(experiment_file::String)
    experiment_config, _ = load_comparison_params(experiment_file)

    if !isnothing(log_file(experiment_config))
        mkpath(dirname(log_file(experiment_config)))
        setup_logger(log_file(experiment_config))
    else
        setup_logger()
    end

    g = load_graph(graph_file(experiment_config), experiment_config.graph_type)
    if experiment_config.algorithm_config.load_domain == :edges
        @info "Loaded graph ($(typeof(g))) with $(nv(g)) nodes and $(ne(g)) ($(count(!e.blocked for (_, e) in edges(g))) editable) edges."
    elseif experiment_config.algorithm_config.load_domain == :nodes
        @info "Loaded graph ($(typeof(g))) with $(nv(g)) ($(count(!n.blocked for (_, n) in nodes(g))) editable) nodes and $(ne(g)) edges."
    end
    trips = load_trips(trips_file(experiment_config), experiment_config.travelers, experiment_config.trip_type)
    @info "Loaded $(sum([length(trip_vector) for trip_vector in values(trips)])) unique trips ($(typeof(first(values(trips))[1]))) between $(length(unique([station for trip_vector in values(trips) for trip in trip_vector for station in [trip.origin, trip.destination]]))) stations."

    result = calculate_base_comparison_state(g, trips, experiment_config.algorithm_config, [t.id for t in experiment_config.travelers])

    save_comparison_state_result(output_file(experiment_config), result)

    return result
end


"""
Calculates the comparison state for the experiment and bike paths specified in `experiment_file`
and writing it to `output_file(experiment)`. The file is loaded with [`load_comparison_params`](@ref).
"""
function calculate_comparison_state(experiment_file::String)
    experiment_config, edge_infra, node_infra = load_comparison_params(experiment_file)

    if !isnothing(log_file(experiment_config))
        mkpath(dirname(log_file(experiment_config)))
        setup_logger(log_file(experiment_config))
    else
        setup_logger()
    end

    g = load_graph(graph_file(experiment_config), experiment_config.graph_type)
    if experiment_config.algorithm_config.load_domain == :edges
        @info "Loaded graph ($(typeof(g))) with $(nv(g)) nodes and $(ne(g)) ($(count(!e.blocked for (_, e) in edges(g))) editable) edges."
    elseif experiment_config.algorithm_config.load_domain == :nodes
        @info "Loaded graph ($(typeof(g))) with $(nv(g)) ($(count(!n.blocked for (_, n) in nodes(g))) editable) nodes and $(ne(g)) edges."
    end
    trips = load_trips(trips_file(experiment_config), experiment_config.travelers, experiment_config.trip_type)
    @info "Loaded $(sum([length(trip_vector) for trip_vector in values(trips)])) unique trips ($(typeof(first(values(trips))[1]))) between $(length(unique([station for trip_vector in values(trips) for trip in trip_vector for station in [trip.origin, trip.destination]]))) stations."

    start_time = now()
    @info "Calculating comparison state."
    result = calculate_comparison_state(g, trips, experiment_config.algorithm_config, edge_infra, node_infra, [t.id for t in experiment_config.travelers])
    @info "Finished comparison state after $(canonicalize(round(now()-start_time, Dates.Second(1))))."

    save_comparison_state_result(output_file(experiment_config), result)

    return result
end

"""
Given a graph `g`, `trips`, an `algorithm_config` and a dict of `edge_infra` and `node_infra`,
calculates the comparison state for this graph, returning a [`ComparisonStateResult`](@ref).
This comparison state is used as a comparison point for the [`core_algorithm`](@ref).
"""
function calculate_comparison_state(g, trips, algorithm_config, edge_infra, node_infra, traveler_type_ids::Vector{Int}=[1])
    # we do not care about save_edge_loads, minmode
    # in the algorithm_config struct. (should we build a comparison_config struct?)

    # just that no one expects different things when changing these fields of the config.
    @assert algorithm_config.buildup == false "buildup has to be false for the comparison state"
    @assert algorithm_config.save_edge_loads == false "save_edge_loads should be false for the comparison state"
    @assert algorithm_config.minmode == PureCyclists() "minmode should be PureCyclists for the comparison state"

    trips = set_baseline_demand(trips, g, algorithm_config)

    prepare_graph!(g, algorithm_config)
    for (k, e) in edges(g)
        if algorithm_config.use_existing_infrastructure && e.ex_inf && !(k in keys(edge_infra))
            edge_infra[k] = e.ex_inf_quality
        end
        if !e.blocked  # blocked state gets set in prepare_graph! depending on the config
            while e.bike_path_quality > get(edge_infra, k, 0)
                edit_edge!(e)
            end
        end
    end
    for (k, n) in nodes(g)
        if algorithm_config.use_existing_infrastructure && n.size_exinf > 0 && n.bike_sharing_exinf > 0 && !(k in keys(node_infra))
            node_infra[k] = (n.size_exinf, n.bike_sharing_exinf)
        end
        if !n.blocked  # blocked state gets set in prepare_graph! depending on the config
            while n.size > get(node_infra, k, (0, 0))[1] && n.bike_sharing > get(node_infra, k, (0, 0))[2]
                edit_node!(n)
            end
        end
    end

    shortest_path_states, trips_od_state_mapping, _ = create_shortest_path_states(g, trips)
    set_trip_weight!(shortest_path_states, trips_od_state_mapping)
    algorithm_config_edge_load = @set algorithm_config.load_domain = :edges
    path_edge_loads = init_minmode_state(algorithm_config_edge_load, shortest_path_states, g)

    # reuse core result and aggregation thereof
    core_result = CoreAlgorithmResult(1, init_gains(g), TravelerTypeSplit(traveler_type_ids, 1), TravelerTypeSplit(traveler_type_ids, 1))

    core_result.total_cost[1] = total_cost(g, edge_infra, node_infra, algorithm_config.use_existing_infrastructure)

    aggregate_result!(core_result, g, shortest_path_states, 1, trips_od_state_mapping)

    edge_loads = Dict(k => path_edge_loads.aggregated_loads[k...] for k in keys(edges(g)))

    # copy over stuff to new comparison state result
    real_distance = TotalRealDistance(core_result.total_real_distances_traveled, 1)

    return ComparisonStateResult(
        core_result.total_cost[1],
        core_result.bike_path_percentage[1],
        real_distance,
        core_result.total_felt_distance_traveled[1],
        core_result.total_utility[1],
        core_result.number_on_street[1],
        edge_infra,
        node_infra,
        edge_loads
    )
end


"""
Save the [`result::ComparisonStateResult`](@ref ComparisonStateResult)
to a `json` file stored at `file`.
"""
function save_comparison_state_result(file, result)
    @info "Saving comparison results..."
    mkpath(dirname(file))
    open(file, "w") do io
        write(io, to_json(result))
    end
end

"""
Load a [`ComparisonStateResult`](@ref) from a `json` file stored at `file`.
"""
function load_comparison_state_result(file)
    deser_json(ComparisonStateResult, read(file))
end

"""
Get the edges constructed so far from the a [`CoreAlgorithmResult`](@ref)
stored in `algo_file` for the same bike path percentage as in the `comp_file`.
"""
function get_comparison_bp_from_algorithm_results(algo_file, comp_file, buildup=false)
    algo_data = deser_json(CoreAlgorithmResult, read(algo_file))
    comp_data = deser_json(ComparisonStateResult, read(comp_file))

    if buildup
        bike_paths = algo_data.edited_edges
        bpp_algo = algo_data.bike_path_percentage
    else
        bike_paths = reverse(algo_data.edited_edges)
        bpp_algo = reverse(algo_data.bike_path_percentage)
    end

    idx = partialsortperm(abs.(bpp_algo .- comp_data.bike_path_percentage), 1)

    return bike_paths[1:idx]
end

function calculate_base_times(experiment_file)
    experiment_config = load_experiment(experiment_file)
    algorithm_config = experiment_config.algorithm_config

    if !isnothing(log_file(experiment_config))
        mkpath(dirname(log_file(experiment_config)))
        setup_logger(log_file(experiment_config), experiment_config.save)
    else
        setup_logger(experiment_config.save)
    end

    g = load_graph(graph_file(experiment_config), experiment_config.graph_type)

    (ex_inf_perc, total_len, nbr_of_edges) = ex_inf_percentage(g)
    @info "Total bike network length: $nbr_of_edges edges with $total_len km and $(ex_inf_perc*100)% ex inf."

    if algorithm_config.load_domain == :edges
        @info "Loaded graph ($(typeof(g))) with $(nv(g)) nodes and $(ne(g)) ($(count(!e.blocked for (_, e) in edges(g))) editable) edges."
    elseif algorithm_config.load_domain == :nodes
        @info "Loaded graph ($(typeof(g))) with $(nv(g)) ($(count(!n.blocked for (_, n) in nodes(g))) editable) nodes and $(ne(g)) edges."
    end
    trips = load_trips(trips_file(experiment_config), experiment_config.travelers, experiment_config.trip_type)
    @info "Loaded $(sum([length(trip_vector) for trip_vector in values(trips)])) unique trips ($(typeof(first(values(trips))[1]))) between $(length(unique([station for trip_vector in values(trips) for trip in trip_vector for station in [trip.origin, trip.destination]]))) stations."

    @info "Calculating travel times."
    trips = set_baseline_demand(trips, g, algorithm_config)
    od_pairs = unique([(trip.origin, trip.destination) for trip_vector in values(trips) for trip in trip_vector])
    
    trip_times = Dict("$od" => Dict("1" => -1.0, "2" => -1.0, "3" => -1.0, "4" => -1.0) for od in od_pairs)
    for (_, trips_o) in trips
        for trip in trips_o
            trip_times["($(trip.origin), $(trip.destination))"]["$(trip.traveler.id)"] = trip.t_0
        end
    end

    save_comparison_state_result(output_file(experiment_config), trip_times)
end

function calculate_optimal_times(experiment_file)
    experiment_config = load_experiment(experiment_file)
    optimal_config = AlgorithmConfig(
        buildup=false,
        use_existing_infrastructure=false,
        add_exinf_edges=Dict((-1, -1) => 0),
        add_exinf_nodes=Dict(-1 => (0, 0)),
        use_blocked_infrastructure=false,
        add_blocked_edges=[(-1, -1)],
        add_blocked_nodes=[-1],
        built_from_scratch=false,
        save_edge_loads=false,
        load_domain=experiment_config.algorithm_config.load_domain,
        minmode=PureCyclists(),
        check_load=algo_config.check_load,
        reference_mode=experiment_config.algorithm_config.reference_mode,
    )

    if !isnothing(log_file(experiment_config))
        mkpath(dirname(log_file(experiment_config)))
        setup_logger(log_file(experiment_config), experiment_config.save)
    else
        setup_logger(experiment_config.save)
    end

    g = load_graph(graph_file(experiment_config), experiment_config.graph_type)
    prepare_graph!(g, optimal_config)
    if algorithm_config.load_domain == :edges
        @info "Loaded graph ($(typeof(g))) with $(nv(g)) nodes and $(ne(g)) ($(count(!e.blocked for (_, e) in edges(g))) editable) edges."
    elseif algorithm_config.load_domain == :nodes
        @info "Loaded graph ($(typeof(g))) with $(nv(g)) ($(count(!n.blocked for (_, n) in nodes(g))) editable) nodes and $(ne(g)) edges."
    end
    trips = load_trips(trips_file(experiment_config), experiment_config.travelers, experiment_config.trip_type)
    @info "Loaded $(sum([length(trip_vector) for trip_vector in values(trips)])) unique trips ($(typeof(first(values(trips))[1]))) between $(length(unique([station for trip_vector in values(trips) for trip in trip_vector for station in [trip.origin, trip.destination]]))) stations."

    travelers = unique([trip.traveler for trip_vector in values(trips) for trip in trip_vector])
    optimal_travelers = Dict([
        (t.id, Traveler(
            id=t.id,
            mode=t.mode,
            fraction=t.fraction,
            bike_speed=t.bike_speed,
            walk_speed=t.walk_speed,
            pre_pt_bike=t.pre_pt_bike,
            post_pt_bike=t.post_pt_bike,
            car_traffic_impact=Dict([(k, 0.0) for k in keys(t.car_traffic_impact)]),
            bike_infrastructure_impact=Dict([(k, 0.0) for k in keys(t.bike_infrastructure_impact)]),
            speed_limit_impact=Dict([(k, 0.0) for k in keys(t.speed_limit_impact)]),
            slope_penalty=t.slope_penalty,
            intersection_penalty=Dict([(k, 0.0) for k in keys(t.intersection_penalty)]),
            bike_sharing_start=Dict([(k, 0.0) for k in keys(t.bike_sharing_start)]),
            bike_sharing_end=Dict([(k, 0.0) for k in keys(t.bike_sharing_end)]),
            bike=t.bike,
            bike_sharing=t.bike_sharing,
            public_transport=t.public_transport,
        )
        )
        for t in travelers])
    trips_new = Dict([(trip_origin, [@set trip.traveler = optimal_travelers[trip.traveler.id] for trip in trip_vector]) for (trip_origin, trip_vector) in trips])

    sps, _, _ = create_shortest_path_states(g, trips_new; aggregator=EverythingAggregator)
    trips = Dict{Int,valtype(trips_new)}()
    for state in sps
        for trip in state.trips
            if !haskey(trips, trip.origin)
                trips[trip.origin] = []
            end
            trip_new = @set trip.t_0 = state.felt_length[trip.destination]
            push!(trips[trip_new.origin], trip_new)
        end
    end

    od_pairs = unique([(trip.origin, trip.destination) for trip_vector in values(trips) for trip in trip_vector])
    
    trip_times = Dict("$od" => Dict("1" => -1.0, "2" => -1.0, "3" => -1.0, "4" => -1.0) for od in od_pairs)
    for (_, trips_o) in trips
        for trip in trips_o
            trip_times["($(trip.origin), $(trip.destination))"]["$(trip.traveler.id)"] = trip.t_0
        end
    end

    save_comparison_state_result(output_file(experiment_config), trip_times)
end

"""
Save an [`Experiment`](@ref) and a list of edges `edge_infra` and node `node_infra` which should have
bike infrastructure on them to a `json` file at `file`.
"""
function save_comparison_params(file, experiment_config, edge_infra, node_infra)
    edge_infra = Dict(string(k) => v for (k, v) in edge_infra)
    node_infra = Dict(string(k) => v for (k, v) in node_infra)
    data = @ntuple experiment_config edge_infra node_infra
    open(file, "w") do io
        print(io, to_pretty_json(data))
    end
end

"""
Load an [`Experiment`](@ref) and a list ofedges `edge_infra` and node `node_infra` which should have
bike infrastructure on them from a `json` file at `file`.
"""
function load_comparison_params(file)
    data = JSON.parsefile(file)
    experiment_config = Serde.deser(Experiment, data["experiment_config"])
    edge_infra = Dict(_parse_pair(k) => Int(v) for (k, v) in data["edge_infra"])
    node_infra = Dict(_parse_pair(k) => Int.(tuple(v...)) for (k, v) in data["node_infra"])
    return experiment_config, edge_infra, node_infra
end