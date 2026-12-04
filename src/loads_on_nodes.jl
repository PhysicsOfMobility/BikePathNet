# MARK: Element types
"""
Type to communicate that the minimal loaded element is a node, together with its `id`.
"""
struct MinLoadedNode
    id::Int
end

"Turns a [`MinLoadedNode`](@ref) into a tuple of the [`Node`](@ref) in the graph `g`."
to_node_iter(n::MinLoadedNode, g) = (nodes(g)[n.id],)

"Turns the [`MinLoadedNode`](@ref) into the `id` for the gains dictionary."
to_gains_key(n::MinLoadedNode) = n.id

"Tests if the [`MinLoadedNode`](@ref) is non-existent (i.e. `id` is -1)."
is_non_existent(n::MinLoadedNode) = n.id == -1

"Dispatch helpers so that `core_algorithm` can treat edges and nodes uniformly."
to_element_iter(e::Union{MinLoadedEdge,MinLoadedSegment}, g) = to_edge_iter(e, g)
to_element_iter(n::MinLoadedNode, g) = to_node_iter(n, g)


# MARK: Minmode state for nodes
"""
Minmode state for loads on nodes. One generic container for all node minmodes `M`.
Loads are stored as dense vectors indexed by node id.
`order` is only used by [`FixedOrderMinmode`](@ref).
"""
struct NodeMinmodeState{M<:AbstractMinmode} <: AbstractMinmodeState
    aggregated_loads::Vector{Float64}
    individual_loads::Vector{Vector{Float64}}
    algorithm_config::AlgorithmConfig
    g::Graph
    order::Vector{Int}
end

const NODE_DETOUR_MINMODES = Union{TotalDetour,TotalDetourPerCost}
const NODE_TTE_MINMODES = Union{TotalTravelTimeEstimation,TotalTravelTimeEstimationPerCost}
const NODE_TTE_CAPPED_MINMODES = Union{TotalTravelTimeEstimationCapped,TotalTravelTimeEstimationCappedPerCost}
const NODE_PER_COST_MINMODES = Union{TotalTravelTimeEstimationPerCost,
    TotalTravelTimeEstimationCappedPerCost,
    TotalDetourPerCost}
# Nodes have no length, so the *PerLength / CyclistsLengthNormed minmodes are not available.
const NODE_MINMODES = Union{PureCyclists,
    NODE_TTE_MINMODES,
    NODE_TTE_CAPPED_MINMODES,
    NODE_DETOUR_MINMODES,
    FixedOrderMinmode}

# MARK: init
function init_node_minmode_state(alg_conf::AlgorithmConfig, _, _)
    throw(ArgumentError("Minmode $(typeof(alg_conf.minmode)) is not available for load_domain=:nodes."))
end

function init_node_minmode_state(alg_conf::AlgorithmConfig{M}, shortest_path_states, g::Graph) where {M<:NODE_MINMODES}
    n = length(shortest_path_states[1].felt_length)
    order = alg_conf.minmode isa FixedOrderMinmode ? Int.(alg_conf.minmode.order) : Int[]
    state = NodeMinmodeState{M}(zeros(n), [zeros(n) for _ in shortest_path_states], alg_conf, g, order)
    _populate_node_loads!(state, shortest_path_states, g)
    return state
end

function _populate_node_loads!(state::NodeMinmodeState, shortest_path_states, g)
    for (i, sps) in enumerate(shortest_path_states)
        set_path_loads!(state, i, path_loads(state, sps, g))
    end
    return state
end

function _populate_node_loads!(state::NodeMinmodeState{<:NODE_DETOUR_MINMODES}, shortest_path_states, g)
    pbar = ProgressBar(collect(enumerate(shortest_path_states)), printing_delay=1.0)
    set_description(pbar, "Setting up node minmode state")
    load_channel = Channel(length(shortest_path_states))
    load_task = Threads.@spawn begin
        Threads.@threads for (i, sps) in pbar
            put!(load_channel, (i, path_loads(state, sps, g)))
        end
        close(load_channel)
    end
    sync_task = Threads.@spawn for (i, loads) in load_channel
        set_path_loads!(state, i, loads)
    end
    wait(load_task)
    wait(sync_task)
    return state
end

# MARK: per-trip node loads
# Which trips count at all (same convention as on streets: only cyclists, except for fixed order).
_counts_trip(::NodeMinmodeState, trip) = trip.traveler.bike
_counts_trip(::NodeMinmodeState{<:FixedOrderMinmode}, trip) = true

_node_trip_load(::NodeMinmodeState{PureCyclists}, trip, _, _) = number_of_users(trip)
_node_trip_load(::NodeMinmodeState{<:FixedOrderMinmode}, trip, _, _) = number_of_users(trip)

"""
Utility (time) penalty of the intersection if its quality level would be reduced by one.
Node analogue of [`bike_infrastructure_change`](@ref).
"""
function intersection_change(node, traveler)
    if node.size > node.size_exinf
        return traveler.intersection_penalty[node.size-1]
    else
        return traveler.intersection_penalty[node.size_exinf]
    end
end

function _node_trip_load(::NodeMinmodeState{<:NODE_TTE_MINMODES}, trip, _, node)
    delta_intersection = intersection_change(node, trip.traveler) - intersection_impact(node, trip.traveler)
    return number_of_users(trip) * delta_intersection
end

function _node_trip_load(::NodeMinmodeState{<:NODE_TTE_CAPPED_MINMODES}, trip, sps, node)
    new_penalty = node.built_from_scratch ? Inf : intersection_change(node, trip.traveler)
    delta_intersection = new_penalty - intersection_impact(node, trip.traveler)
    return number_of_users(trip) * min(delta_intersection, trip.t_0 - sps.felt_length[trip.destination])
end

"""
Loads caused by the trips of `shortest_path_state` on the nodes. Every node that is entered
along a shortest path (i.e. where an intersection penalty is applied) receives the load.
"""
function path_loads(state::NodeMinmodeState, shortest_path_state, _)
    loads = zeros(length(state.aggregated_loads))
    for trip in shortest_path_state.trips
        _counts_trip(state, trip) || continue
        dst = trip.destination
        while dst != trip.origin
            node = state.g.nodes[dst]
            if node.bike
                loads[dst] += _node_trip_load(state, trip, shortest_path_state, node)
            end
            dst = shortest_path_state.predecessor[dst]
        end
    end
    return loads
end

function set_path_loads!(state::NodeMinmodeState, path_id, path_loads)
    state.aggregated_loads .-= state.individual_loads[path_id]
    state.aggregated_loads .+= path_loads
    state.individual_loads[path_id] = path_loads
    return state
end

# MARK: total detour on nodes
"Iterator of ids of nodes that can still be edited."
editable_nodes(g::Graph) = (id for (id, n) in nodes(g) if !(n.edited || n.blocked))

function can_state_route_change_for_min_total_detour(shortest_path_state, node::Node, algorithm_config)
    algorithm_config.buildup && return true
    for trip in shortest_path_state.trips
        dst = trip.destination
        while dst != trip.origin
            dst == node.id && return true
            dst = shortest_path_state.predecessor[dst]
        end
    end
    return false
end

function path_loads(state::NodeMinmodeState{<:NODE_DETOUR_MINMODES}, shortest_path_state, _)
    buildup = state.algorithm_config.buildup
    len_before = sum(shortest_path_state.trips) do trip
        number_of_users(trip) * shortest_path_state.felt_length[trip.destination]
    end
    detours = zeros(length(state.aggregated_loads))
    g_new = deepcopy(state.g)  # deepcopy for parallel processing

    for id in editable_nodes(g_new)
        node = g_new.nodes[id]
        can_state_route_change_for_min_total_detour(shortest_path_state, node, state.algorithm_config) || continue

        change = edit_node!(node; buildup=buildup)
        sps_new = ShortestPathState(g_new, shortest_path_state.trips)
        dynamic_vars = build_dynamic_variables(sps_new)
        solve_shortest_paths!(sps_new, dynamic_vars..., g_new)
        len_after = sum(sps_new.trips) do trip
            number_of_users(trip) * sps_new.felt_length[trip.destination]
        end
        detours[id] = abs(len_after - len_before)
        edit_node_back!(node, change; buildup=buildup)

    end
    return detours
end

# MARK: node load
"""
    _node_load(n::Node, minstate::NodeMinmodeState)

Returns the load on the node `n` according to the `minstate`.
"""
_node_load(n, minstate::NodeMinmodeState) = minstate.aggregated_loads[n.id]
_node_load(n, minstate::NodeMinmodeState{<:NODE_PER_COST_MINMODES}) = minstate.aggregated_loads[n.id] / cost(n)

# MARK: minimal loaded node
minimal_loaded_element(g::Graph, minstate::NodeMinmodeState, algorithm_config) = minimal_loaded_node(g, minstate, algorithm_config)
# segments of nodes are not supported, forward to the underlying graph
minimal_loaded_element(g::SegmentGraph, minstate::NodeMinmodeState, algorithm_config) = minimal_loaded_node(g.graph, minstate, algorithm_config)

"""
Returns the [`MinLoadedNode`](@ref) of the [`Graph`](@ref) `g` which should be edited next according to the `algorithm_config`.
"""
function minimal_loaded_node(g::Graph, minstate, algorithm_config)
    worst = algorithm_config.buildup ? -Inf : Inf
    best_node = -1
    best_load = worst
    for id in shuffle(collect(keys(g.nodes)))
        n = g.nodes[id]
        (n.edited || n.blocked) && continue
        next_load = _node_load(n, minstate)
        next_load = isnan(next_load) ? worst : next_load
        if algorithm_config.buildup ? next_load >= best_load : next_load <= best_load
            best_node = id
            best_load = next_load
        end
    end
    return MinLoadedNode(best_node), best_load > 0.0
end

"Fixed-order variant: the next node is taken from the `order` stored in the `minstate`."
function minimal_loaded_node(g::Graph, minstate::NodeMinmodeState{<:FixedOrderMinmode}, _)
    id = popfirst!(minstate.order)
    return MinLoadedNode(id), _node_load(g.nodes[id], minstate) > 0.0
end

# MARK: editing nodes
"""
Edits the [`Node`](@ref) `n` by changing `size` and `bike_sharing` by one level each
(decreasing when `buildup=false`, increasing when `buildup=true`).
A property that already is at its bound (`size_exinf`/`bike_sharing_exinf` when removing, `2` when building)
is left unchanged. `edited` is set to `true` once both properties reached their bound.

Returns a named tuple describing what has been changed, to be passed to [`edit_node_back!`](@ref).
"""
function edit_node!(n; buildup=false)
    was_edited = n.edited
    size_changed = false
    bs_changed = false

    if !buildup
        if n.size > n.size_exinf
            n.size -= 1
            size_changed = true
        end
        if n.bike_sharing > n.bike_sharing_exinf
            n.bike_sharing -= 1
            bs_changed = true
        end
        if n.size <= n.size_exinf && n.bike_sharing <= n.bike_sharing_exinf
            n.edited = true
        end
    else
        if n.size < 2
            n.size += 1
            size_changed = true
        end
        if n.bike_sharing < 2
            n.bike_sharing += 1
            bs_changed = true
        end
        if n.size >= 2 && n.bike_sharing >= 2
            n.edited = true
        end
    end
    return (size=size_changed, bike_sharing=bs_changed, edited=was_edited)
end

"""
Un-edits the [`Node`](@ref) `n`, reverting exactly the changes recorded in `change`
(the return value of [`edit_node!`](@ref)). Node analogue of [`edit_edge_back!`](@ref).
"""
function edit_node_back!(n, change; buildup=false)
    step = buildup ? -1 : 1
    change.size && (n.size += step)
    change.bike_sharing && (n.bike_sharing += step)
    n.edited = change.edited
    return n
end
