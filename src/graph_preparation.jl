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
        if algorithm_config.load_domain == :edges
            edge.bike_path = !algorithm_config.buildup || edge.ex_inf
            edge.bike_path_quality = algorithm_config.buildup ? edge.ex_inf_quality : 2
        else
            edge.bike_path = edge.ex_inf
            edge.bike_path_quality = edge.ex_inf_quality
        end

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

    for (node_id, node) in g.nodes
        if haskey(algorithm_config.add_exinf_nodes, node_id)
            node.size_exinf, node.bike_sharing_exinf = algorithm_config.add_exinf_nodes[node_id]
        end
        if node_id in algorithm_config.add_blocked_nodes
            node.blocked = true
        end

        # if we use existing infrastructure
        if !algorithm_config.use_existing_infrastructure
            node.size_exinf = 0
            node.bike_sharing_exinf = 0
        end
        if algorithm_config.load_domain == :nodes
            node.size = algorithm_config.buildup ? node.size_exinf : 2
            node.bike_sharing = algorithm_config.buildup ? node.bike_sharing_exinf : 2
        else
            node.size = node.size_exinf
            node.bike_sharing = node.bike_sharing_exinf
        end

        if algorithm_config.use_blocked_infrastructure
            if node.blocked
                node.size = node.size_exinf
                node.bike_sharing = node.bike_sharing_exinf
                node.edited = true
            end
        else
            node.blocked = false
        end
        
        # if we use assume nodes can be built from scratch
        if !algorithm_config.built_from_scratch
            node.built_from_scratch = false
        end
    end

    return g
end