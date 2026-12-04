# MARK: TotalRealDistances
"""
Container for all total real distances travelled by all travelers at each step
of the algorithm. The distances are resolved by street type. (See [`real_distance_traveled_on`](@ref))
"""
struct TotalRealDistances
    on_all::Vector{Float64}
    on_street::Vector{Float64}
    on_primary::Vector{Float64}
    on_secondary::Vector{Float64}
    on_tertiary::Vector{Float64}
    on_residential::Vector{Float64}
    on_bike_path::Vector{Float64}
end
"Graph constructor for [`TotalRealDistances`](@ref)."
TotalRealDistances(g) = TotalRealDistances(ne(g) + 1)
"Run length constructor for [`TotalRealDistances`](@ref)."
function TotalRealDistances(run_length::Int)
    return TotalRealDistances(
        zeros(Float64, run_length),
        zeros(Float64, run_length),
        zeros(Float64, run_length),
        zeros(Float64, run_length),
        zeros(Float64, run_length),
        zeros(Float64, run_length),
        zeros(Float64, run_length)
    )
end

"""
Set, in the [`result::TotalRealDistances`](@ref TotalRealDistances),
the real distances travelled by all travelers in the `shortest_path_states`
for the current `iteration` of the algorithm.
"""
function aggregate_result!(result::TotalRealDistances, shortest_path_states, iteration)
    result.on_primary[iteration] = sum(real_distance_traveled_on(state, :primary) for state in shortest_path_states)
    result.on_secondary[iteration] = sum(real_distance_traveled_on(state, :secondary) for state in shortest_path_states)
    result.on_tertiary[iteration] = sum(real_distance_traveled_on(state, :tertiary) for state in shortest_path_states)
    result.on_residential[iteration] = sum(real_distance_traveled_on(state, :residential) for state in shortest_path_states)
    result.on_bike_path[iteration] = sum(real_distance_traveled_on(state, :bike_path) for state in shortest_path_states)

    result.on_street[iteration] = result.on_primary[iteration] +
                                  result.on_secondary[iteration] +
                                  result.on_tertiary[iteration] +
                                  result.on_residential[iteration]

    result.on_all[iteration] = result.on_street[iteration] + result.on_bike_path[iteration]
end

# MARK: Edge and Segment Gains
const GainsTripID = @NamedTuple{origin::Int, destination::Int, traveler_id::Int}
function deser_trip_id(k)
    k_dict = parse_json(k)
    return GainsTripID((k_dict["origin"], k_dict["destination"], k_dict["traveler_id"]))
end

"""
Container for change in total felt length when editing each edge, resolved by traveler and trip.
If the change is zero, nothing is stored.
Used when the graph is a [`Graph`](@ref).
"""
struct EdgeGains
    gains::Dict{Tuple{Int,Int},Dict{GainsTripID,Float64}}
end
"Empty constructor for [`EdgeGains`](@ref)."
EdgeGains() = EdgeGains(Dict())

function Serde.deser(::Type{EdgeGains}, ::Type{Dict{Tuple{Int,Int},Dict{GainsTripID,Float64}}}, val_dict)
    return Dict((parse_json(k)...,) => Dict(deser_trip_id(k2) => v2 for (k2, v2) in v) for (k, v) in val_dict)
end

"""
Container for change in total felt length when editing each segment, resolved by traveler and trip.
If the change is zero, nothing is stored.
Used when the graph is a [`SegmentGraph`](@ref).
"""
struct SegmentGains
    gains::Dict{Int,Dict{GainsTripID,Float64}}
end
"Empty constructor for [`SegmentGains`](@ref)."
SegmentGains() = SegmentGains(Dict())

function Serde.deser(::Type{SegmentGains}, ::Type{Dict{Int,Dict{GainsTripID,Float64}}}, val_dict)
    return Dict(parse_json(k) => Dict(deser_trip_id(k2) => v2 for (k2, v2) in v) for (k, v) in val_dict)
end

"""
Container for change in total felt length when editing each node, resolved by traveler and trip.
Used when `load_domain == :nodes`.
"""
struct NodeGains
    gains::Dict{Int,Dict{GainsTripID,Float64}}
end
NodeGains() = NodeGains(Dict())

function Serde.deser(::Type{NodeGains}, ::Type{Dict{Int,Dict{GainsTripID,Float64}}}, val_dict)
    return Dict(parse_json(k) => Dict(deser_trip_id(k2) => v2 for (k2, v2) in v) for (k, v) in val_dict)
end

function Serde.SerJson.ser_value(::Type{<:Union{EdgeGains,SegmentGains,NodeGains}}, ::Val{:gains}, v)
    return Dict(to_json(k1) => Dict(to_json(k2) => v2 for (k2, v2) in v1) for (k1, v1) in v)
end


"""
Add the gains in felt length caused by editing the element `min_element` to the `gains` container.
"""
function aggregate_gains!(gains, min_element, state, lengths_before, lengths_after)
    gains_key = to_gains_key(min_element)
    if !haskey(gains.gains, gains_key)
        gains.gains[gains_key] = Dict()
    end
    for trip in state.trips
        before = lengths_before[trip.destination]
        after = lengths_after[trip.destination]
        gain = after - before
        gain == 0.0 && continue
        tripid = (origin=trip.origin, destination=trip.destination, traveler_id=trip.traveler.id)
        gains.gains[gains_key][tripid] = gain
    end
    gains

end

"Create gains container from a [`Graph`](@ref) or [`SegmentGraph`](@ref)."
init_gains(g::Graph) = EdgeGains()
init_gains(g::SegmentGraph) = SegmentGains()
init_gains(g, load_domain::Symbol) = load_domain == :nodes ? NodeGains() : init_gains(g)

# MARK: 

"""
Container for total felt length or number of users split by traveler.
"""
struct TravelerTypeSplit
    split::Dict{Int,Vector{Float64}}
end
"Empty constructor for [`EdgeGains`](@ref)."
TravelerTypeSplit() = TravelerTypeSplit(Dict())
TravelerTypeSplit(traveler_types::Vector{Int}, run_length::Int) = TravelerTypeSplit(Dict((tt_id, zeros(Float64, run_length)) for tt_id in traveler_types))

function Serde.deser(::Type{TravelerTypeSplit}, ::Dict{Int,Vector{Float64}}, val_dict)
    return Dict(parse(Int, string(k)) => v for (k, v) in val_dict)
end

function Serde.SerJson.ser_value(::Type{<:TravelerTypeSplit}, ::Val{:split}, s)
    return Dict(to_json(k) => v for (k, v) in s)
end

"""
Aggregate the traveler specific total travel times for the current `iteration`, 
given the shortest paths in `shortest_path_states`.
"""
function aggregate_travel_time_split!(split, shortest_path_states, iteration)
    for state in shortest_path_states
        split.split[state.traveler.id][iteration] += total_felt_distance_traveled(state)
    end
end

"""
Aggregate the traveler specific number of users for the current `iteration`, 
given the shortest paths in `shortest_path_states`.
"""
function aggregate_number_of_users_split!(split, shortest_path_states, iteration)
    for state in shortest_path_states
        split.split[state.traveler.id][iteration] += sum(number_of_users(trip) for trip in state.trips)
    end
end

# MARK: CoreAlgorithmResult
"""
Result of running the [`core_algorithm`](@ref). Tracks all relevant data for each iteration and edge.
"""
mutable struct CoreAlgorithmResult{T}
    # per step data
    "cost of the edge edited at each step"
    total_cost::Vector{Float64}
    "percentage of bike path in the network at each step"
    bike_path_percentage::Vector{Float64}
    "real distances traveled by all travelers at each step, resolved by street type"
    total_real_distances_traveled::TotalRealDistances
    "total felt distance traveled by all travelers at each step"
    total_felt_distance_traveled::Vector{Float64}
    "total felt distance traveled by all travelers at each step resolved by traveler types"
    total_felt_distance_traveled_per_type::TravelerTypeSplit
    "total number of users at each step resolved by traveler types"
    number_of_users_per_type::TravelerTypeSplit
    "total utility for all travelers at each step"
    total_utility::Vector{Float64}
    "number of travelers which travel on a street without a bike path anywhere on their trip, at each step of the algorithm"
    number_on_street::Vector{Float64}

    # edge data for other things
    "Vector of all edges that have been edited, in order"
    edited_edges::Vector{Tuple{Int,Int}}
    "Vector of all segments that have been edited, in order"
    edited_segments::Vector{Int}
    "Vector of all nodes that have been edited, in order (only for `load_domain == :nodes`)"
    edited_nodes::Vector{Int}
    "all edges which have not been used by travelers"
    unused_edges::Vector{Tuple{Int,Int}}
    "all nodes which have not been used by travelers"
    unused_nodes::Vector{Int}

    "number of used edges"
    cut::Int

    "gains as a result of editing the edges/segments"
    gains::T
end

"""
    CoreAlgorithmResult(g)

Graph constructor for [`CoreAlgorithmResult`](@ref).
"""
CoreAlgorithmResult(g) = CoreAlgorithmResult(ne(g) + 1, init_gains(g), TravelerTypeSplit(), TravelerTypeSplit())

"""
    CoreAlgorithmResult(run_length::Int, gains=EdgeGains())

Run length constructor for [`CoreAlgorithmResult`](@ref).
"""
function CoreAlgorithmResult(run_length::Int, gains=EdgeGains(), distance_splits=TravelerTypeSplit(), nbr_of_users_split=TravelerTypeSplit(), )
    return CoreAlgorithmResult(
        zeros(Float64, run_length),
        zeros(Float64, run_length),
        TotalRealDistances(run_length),
        zeros(Float64, run_length),
        distance_splits,
        nbr_of_users_split,
        zeros(Float64, run_length),
        zeros(Float64, run_length),
        Tuple{Int,Int}[],
        Int[],
        Int[],
        Tuple{Int,Int}[],
        Int[],
        0,
        gains
    )
end


function Base.show(io::IO, ::MIME"text/plain", result::T) where {T<:CoreAlgorithmResult}
    println(io, T, " with ", length(result.total_cost), " iterations.")
end

######## deserialisation of result ########
function Serde.deser(::Type{<:CoreAlgorithmResult}, T::Type{Vector{Tuple{Int,Int}}}, data)
    return T([(d...,) for d in data])
end


"""
Aggregate the current state of the algorithm into the [`result::CoreAlgorithmResult`](@ref CoreAlgorithmResult).
"""
function aggregate_result!(result::CoreAlgorithmResult, g, shortest_path_states, iteration, od_to_state_idxs_mapping; load_domain=:edges)
    result.bike_path_percentage[iteration] = progress_percentage(g, load_domain)
    aggregate_result!(result.total_real_distances_traveled, shortest_path_states, iteration)

    result.total_felt_distance_traveled[iteration] = sum(total_felt_distance_traveled(state) for state in shortest_path_states)
    aggregate_travel_time_split!(result.total_felt_distance_traveled_per_type, shortest_path_states, iteration)
    aggregate_number_of_users_split!(result.number_of_users_per_type, shortest_path_states, iteration)
    result.total_utility[iteration] = network_utility(shortest_path_states, od_to_state_idxs_mapping)
    result.number_on_street[iteration] = sum(number_on_street(state) for state in shortest_path_states)
end


# MARK: core algorithm helpers
"""
Set all relevant values in [`result::CoreAlgorithmResult`](@ref CoreAlgorithmResult) when the algorithm
first encounters a used edge or segment.
"""
function handle_first_used!(result, g, min_loaded_element, algorithm_config)
    # copy over unused edges and segments
    for e in result.edited_edges
        push!(result.unused_edges, e)
    end
    result.cut = ne(g) - length(result.unused_edges)
    @info "First used bike path (id: $(to_gains_key(min_loaded_element))) after $(length(result.unused_edges)) iterations."
end

# first-used handling for nodes
function handle_first_used!(result, g, min_loaded_element::MinLoadedNode, algorithm_config)
    append!(result.unused_nodes, result.edited_nodes)
    result.cut = nv(g) - length(result.unused_nodes)
    @info "First used node (id: $(to_gains_key(min_loaded_element))) after $(length(result.unused_nodes)) iterations."
end


"""
Get bike path percentages at which to log progress.
"""
function logging_steps(buildup)
    return if buildup
        [i for i in range(0.1, 1.1, 11)]
    else
        [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.025, 0.01, 0, -1]
    end
end

"""
Check if the algorithm should log progress at the current bike path percentage and log if needed.
"""
function log_progress(bike_path_percentage, next_log, buildup, start_time)
    if buildup && bike_path_percentage > next_log
        timedelta = canonicalize(round(now() - start_time, Dates.Second(1)))
        @info "Reached $next_log BIP (buildup) after $(timedelta)"
        return true
    elseif !buildup && bike_path_percentage < next_log
        timedelta = canonicalize(round(now() - start_time, Dates.Second(1)))
        @info "Reached $next_log BIP (removing) after $(timedelta)"
        return true
    else
        return false
    end
end


"""
Returns, given the `path_edge_load`s caused by a single shortest path state,
if that state needs to be recalculated when editing all edges in `current_edge_iter`.
"""
function can_state_route_change(path_edge_load, current_edge_iter, algorithm_config)
    if algorithm_config.buildup || !algorithm_config.check_load
        # if the edge gets better, it might be used, so we have to redo everything
        return true
    else
        # if more than no people use the edge, we have to redo the routing
        return mapreduce(e -> path_edge_load[e.source, e.destination] > 0, |, current_edge_iter)
    end
end

"""
Returns if the given `edge` can (still) be edited, depending wether build up mode is set 
in the `algorithm_config` or not.
"""
function can_edit_edge(edge, algorithm_config)
    if !algorithm_config.buildup
        return edge.bike_path_quality > edge.ex_inf_quality
    else
        return edge.ex_inf_quality != 2
    end
end

"Node analogue of `can_edit_edge`: `true` if at least one of `size` or `bike_sharing` can still be changed."
function can_edit_node(node, algorithm_config)
    if !algorithm_config.buildup
        return node.size > node.size_exinf || node.bike_sharing > node.bike_sharing_exinf
    else
        return node.size < 2 || node.bike_sharing < 2
    end
end

can_edit(e::Edge, algorithm_config) = can_edit_edge(e, algorithm_config)
can_edit(n::Node, algorithm_config) = can_edit_node(n, algorithm_config)

edit!(e::Edge, algorithm_config) = edit_edge!(e, buildup=algorithm_config.buildup)
edit!(n::Node, algorithm_config) = (edit_node!(n, buildup=algorithm_config.buildup); n)

function record_edited!(result, e::Edge)
    push!(result.edited_edges, (e.source, e.destination))
    push!(result.edited_segments, e.seg_id)
end
record_edited!(result, n::Node) = push!(result.edited_nodes, n.id)

"""
Decides if the shortest path state `sps` has to be recalculated after editing `objs`.
Edges use the individual loads of the (pure cyclists) `loads_state`, nodes check the paths directly.
"""
function state_route_may_change(loads_state, _, i, objs, algorithm_config)
    if algorithm_config.check_load
        return can_state_route_change(loads_state.individual_loads[i], objs, algorithm_config)
    else
        return true
    end
end
function state_route_may_change(::NodeMinmodeState, sps, _, objs, algorithm_config)
    if algorithm_config.check_load
        return any(n -> can_state_route_change_for_min_total_detour(sps, n, algorithm_config), objs)
    else
        return true
    end
end

"""
Decides if the loads of shortest path state `sps` hav to be recalculated after editing `objs`.
"""
function state_load_may_change(loads_state, shortest_path_state, route_changed_sps, i, objs, algorithm_config)
    if algorithm_config.check_load
        if shortest_path_state.trips isa Vector{Trip}
            return state_route_may_change(loads_state, shortest_path_state, i, objs, algorithm_config)
        else
            return shortest_path_state.trips[1].origin in route_changed_sps ? true : false
        end
    else
        return true
    end
end

get_affected_states(state_idx, _, ::Type{Trip}) = [state_idx]
get_affected_states(state_idx, state_idxs_same_od_mapping, ::Type{VariableTrip}) = state_idxs_same_od_mapping[state_idx]

"Number of edit steps the node `n` can still take."
function node_edit_steps(n, algorithm_config)
    return algorithm_config.buildup ? max(2 - n.size, 2 - n.bike_sharing) : max(n.size - n.size_exinf, n.bike_sharing - n.bike_sharing_exinf)
end
function edge_edit_steps(e, algorithm_config)
    return algorithm_config.buildup ? (2 - e.ex_inf_quality) : (e.bike_path_quality - e.ex_inf_quality)
end

"Upper bound of iterations of the core algorithm."
function core_run_length(g, algorithm_config)
    if algorithm_config.load_domain == :nodes
        return sum(max(1, node_edit_steps(n, algorithm_config)) for (_, n) in nodes(g) if !n.blocked; init=1)
    else
        return sum(max(1, edge_edit_steps(e, algorithm_config)) for (_, e) in edges(g) if !e.blocked; init=1)
    end
end


# MARK: core_algorithm
"""
The main algorithm, taking
- an unprepared [`Graph`](@ref) or [`SegmentGraph`](@ref) as returned by [`load_graph`](@ref),
- a dictionary of [`Trip`](@ref) or [`VariableTrip`](@ref) as returned by [`load_trips`](@ref),
- and an [`AlgorithmConfig`](@ref)
as input.

It then prepares the graph and runs the main algorithm as specified by the `algorithm_config`,
editing the graph in the process.

It returns a [`CoreAlgorithmResult`](@ref).
"""
function core_algorithm(g, trips, algorithm_config; start_time=now(), traveler_type_ids::Vector{Int}=[1])
    trips = set_baseline_demand(trips, g, algorithm_config)
    trip_type = valtype(valtype((trips)))

    prepare_graph!(g, algorithm_config)

    # create empty result
    run_length = core_run_length(g, algorithm_config)
    result = CoreAlgorithmResult(run_length, init_gains(g, algorithm_config.load_domain), TravelerTypeSplit(traveler_type_ids, run_length), TravelerTypeSplit(traveler_type_ids, run_length))

    @info "Initial calculation started."
    shortest_path_states, od_to_state_idxs_mapping, state_idxs_same_od_mapping = create_shortest_path_states(g, trips)
    set_trip_weight!(shortest_path_states, od_to_state_idxs_mapping)
    pure_config = @set algorithm_config.minmode = PureCyclists()
    path_edge_loads = init_minmode_state(pure_config, shortest_path_states, g)          # dispatches on load_domain
    weighted_path_edge_loads = init_minmode_state(algorithm_config, shortest_path_states, g)

    # setup gains tracking
    lengths_before = [tripwise_total_felt_distance_traveled(state) for state in shortest_path_states]

    # set first entry in result
    result.total_cost[1] = 0.0
    aggregate_result!(result, g, shortest_path_states, 1, od_to_state_idxs_mapping; load_domain=algorithm_config.load_domain)
    @info "Initial calculation ended."

    log_at = logging_steps(algorithm_config.buildup)
    next_log = popfirst!(log_at)

    is_first_used = true
    current_iteration = 2
    while current_iteration <= run_length
        min_loaded_element, is_used = minimal_loaded_element(g, weighted_path_edge_loads, algorithm_config)
        is_non_existent(min_loaded_element) && break

        if is_used && is_first_used
            handle_first_used!(result, g, min_loaded_element, algorithm_config)
            is_first_used = false
        end

        current_elements = to_element_iter(min_loaded_element, g)

        # ------------------------------------------------------------
        # Phase 1: Edit the graph.
        # No routing/load tasks are running during graph mutation.
        # ------------------------------------------------------------
        recalc_needed = false
        for current_element in current_elements
            record_edited!(result, current_element)

            if can_edit(current_element, algorithm_config)
                result.total_cost[current_iteration] = cost(current_element)
                edit!(current_element, algorithm_config)
                recalc_needed = true
            else
                current_element.edited = true
            end
            current_iteration += 1
        end
        
        # recalculate all state that might have changed
        if recalc_needed
            # --------------------------------------------------------
            # Phase 2: Recompute routes.
            # --------------------------------------------------------
            affected_states_channel = Channel(length(shortest_path_states))
            @sync for i in eachindex(shortest_path_states)
                if state_route_may_change(path_edge_loads, shortest_path_states[i], i, current_elements, algorithm_config)
                    state = shortest_path_states[i]
                    Threads.@spawn begin
                        reset_shortest_path_state!(state)
                        dynamic_vars = build_dynamic_variables(state)
                        solve_shortest_paths!(state, dynamic_vars..., g)
                        put!(affected_states_channel, get_affected_states(i, state_idxs_same_od_mapping, trip_type))
                    end
                end
            end
            close(affected_states_channel)
            affected_sps_idx = collect(affected_states_channel)
            affected_sps_idx = unique(k_i for k in affected_sps_idx for k_i in k)
            if !algorithm_config.check_load
                # If we want to reset all loads set affected states to all states.
                affected_sps_idx = eachindex(shortest_path_states)
            end

            # --------------------------------------------------------
            # Phase 3: Update mode-choice weights.
            # --------------------------------------------------------
            set_trip_weight!( shortest_path_states, od_to_state_idxs_mapping)

            # --------------------------------------------------------
            # Phase a: Calculate loads and weighted trip lengths.
            # --------------------------------------------------------
            edge_load_channel = Channel(length(shortest_path_states))
            weighted_edge_load_channel = Channel(length(shortest_path_states))
            gains_channel = Channel(length(shortest_path_states))
            @sync for i in affected_sps_idx
                state = shortest_path_states[i]
                Threads.@spawn begin
                    current_state_loads = path_loads(path_edge_loads, state, g)
                    weighted_current_state_loads = path_loads(weighted_path_edge_loads, state, g)

                    shortest_path_state_lengths = tripwise_total_felt_distance_traveled(state)

                    put!(edge_load_channel, (i, current_state_loads))
                    put!(weighted_edge_load_channel, (i, weighted_current_state_loads))
                    put!(gains_channel, (i, shortest_path_state_lengths))
                end
            end

            close(edge_load_channel)
            close(weighted_edge_load_channel)
            close(gains_channel)

            sync_load_task = Threads.@spawn for (i, loads) in edge_load_channel
                set_path_loads!(path_edge_loads, i, loads)
            end
            sync_weighted_load_task = Threads.@spawn for (i, weighted_loads) in weighted_edge_load_channel
                set_path_loads!(weighted_path_edge_loads, i, weighted_loads)
            end
            sync_gains_task = Threads.@spawn for (i, state_lengths) in gains_channel
                aggregate_gains!(result.gains, min_loaded_element, shortest_path_states[i], lengths_before[i], state_lengths)
                lengths_before[i] = state_lengths
            end

            wait(sync_load_task)
            wait(sync_weighted_load_task)
            wait(sync_gains_task)
        end

        # ------------------------------------------------------------
        # Phase 5: Aggregate the finalized iteration.
        # ------------------------------------------------------------
        result_iteration = current_iteration - 1
        aggregate_result!(result, g, shortest_path_states, result_iteration, od_to_state_idxs_mapping; load_domain = algorithm_config.load_domain)


        if log_progress(result.bike_path_percentage[result_iteration], next_log, algorithm_config.buildup, start_time)
            next_log = isempty(log_at) ?
                (algorithm_config.buildup ? Inf : -Inf) :
                popfirst!(log_at)
        end
    end

    return result
end


# MARK: result IO
"""
Save the [`result::CoreAlgorithmResult`](@ref CoreAlgorithmResult) from running
[`core_algorithm`](@ref) to a `json` file stored at `file`.
"""
function save_core_algorithm_result(file, result)
    @info "Saving algorithm results..."
    mkpath(dirname(file))
    open(file, "w") do io
        write(io, to_json(result))
    end
end

"""
Load a [`CoreAlgorithmResult`](@ref) from a `json` file stored at `file`.
"""
function load_core_algorithm_result(file)
    deser_json(CoreAlgorithmResult, read(file))
end

# MARK: simulation
"""
Given the path to a `json` file containing an [`Experiment`](@ref),
sets up logging, loads the graph and trips, runs the algorithm and saves the result
as specified by the `Experiment`.
"""
function run_simulation(experiment_file)

    experiment_config = load_experiment(experiment_file)
    algorithm_config = experiment_config.algorithm_config

    if !isnothing(log_file(experiment_config))
        mkpath(dirname(log_file(experiment_config)))
        setup_logger(log_file(experiment_config), experiment_config.save)
    else
        setup_logger(experiment_config.save)
    end

    mode = "$(algorithm_config.buildup ? "buildup" : "teardown") on $(algorithm_config.load_domain), $(split(string(typeof(algorithm_config.minmode)), '.')[end]) and $(algorithm_config.use_existing_infrastructure ? "with existing infrastructure" : "without existing infrastructure")"

    g = load_graph(graph_file(experiment_config), experiment_config.graph_type)
    if algorithm_config.load_domain == :edges
        @info "Loaded graph ($(typeof(g))) with $(nv(g)) nodes and $(ne(g)) ($(count(!e.blocked for (_, e) in edges(g))) editable) edges."
    elseif algorithm_config.load_domain == :nodes
        @info "Loaded graph ($(typeof(g))) with $(nv(g)) ($(count(!n.blocked for (_, n) in nodes(g))) editable) nodes and $(ne(g)) edges."
    end
    trips = load_trips(trips_file(experiment_config), experiment_config.travelers, experiment_config.trip_type)
    @info "Loaded $(sum([length(trip_vector) for trip_vector in values(trips)])) unique trips ($(typeof(first(values(trips))[1]))) between $(length(unique([station for trip_vector in values(trips) for trip in trip_vector for station in [trip.origin, trip.destination]]))) stations."

    start_time = now()
    @info "Starting with $mode. Using $(nthreads()) thread(s)."
    result = core_algorithm(g, trips, algorithm_config, start_time=start_time, traveler_type_ids=[t.id for t in experiment_config.travelers])
    @info "Finished [$mode] after $(canonicalize(round(now()-start_time, Dates.Second(1))))."

    save_core_algorithm_result(output_file(experiment_config), result)

    return result
end
