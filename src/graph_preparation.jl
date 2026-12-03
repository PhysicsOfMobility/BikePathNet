"""
Prepare (mutate) the graph `g` to be run with the settings in `algorithm_config`.

For example, if `algorithm_config.buildup==true`, all edges need to be
initialised with `edge.bike_path=true`, as the algorithm will work by
removing the bike path on the least used edges.
"""
function prepare_graph!(g::SpatialGraph, algorithm_config)
    prepare_graph!(g.graph, algorithm_config)
    return g
end
function prepare_graph!(g::SegmentGraph, algorithm_config)
    prepare_graph!(g.graph, algorithm_config)
    return g
end
function prepare_graph!(g::Graph, algorithm_config)
    for ((origin, destination), edge) in g.edges
        if (origin, destination) in keys(algorithm_config.add_exinf_edges)
            edge.ex_inf = true
            edge.ex_inf_quality = algorithm_config.add_exinf_edges[(origin, destination)]
        end
        if (origin, destination) in algorithm_config.add_blocked_edges
            edge.blocked = true
        end

        # if we use existing infrastructure
        if !algorithm_config.use_existing_infrastructure
            edge.ex_inf = false
            edge.ex_inf_quality = 0
        end
        edge.bike_path = !algorithm_config.buildup || edge.ex_inf
        edge.bike_path_quality = algorithm_config.buildup ? edge.ex_inf_quality : 2

        # if we use blocked streets
        if algorithm_config.use_blocked_infrastructure
            if edge.blocked
                # Stays a bike path if there is an exising one
                edge.bike_path = edge.ex_inf
                edge.edited = true
            end
        else
            edge.blocked = false
        end

        # if we use assume edges can be built from scratch
        if !algorithm_config.built_from_scratch
            edge.built_from_scratch = false
        end
    end

    return g
end