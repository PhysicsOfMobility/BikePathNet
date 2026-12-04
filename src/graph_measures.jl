"""
Returns the fraction, by length, of streets in network 'g' which have a bike
path, excluding ramps and blocked streets.
"""
function bike_path_percentage(g)
    bike_length = 0
    total_length = 0
    for (edge, edge_info) in edges(g)
        if !edge_info.blocked && edge_info.bike
            total_length += edge_info.length
            if edge_info.bike_path
                bike_length += edge_info.length
            end
        end
    end
    return bike_length / total_length
end

"Share of the maximal node quality (`size` + `bike_sharing`, each at most 2) over all non-blocked nodes."
function node_quality_percentage(g)
    total = 0
    maxq = 0
    for (_, n) in nodes(g)
        n.blocked && continue
        total += n.size + n.bike_sharing
        maxq += 4
    end
    return maxq == 0 ? 0.0 : total / maxq
end

"Progress measure stored in `bike_path_percentage` of the result."
progress_percentage(g, load_domain) = load_domain == :nodes ? node_quality_percentage(g) : bike_path_percentage(g)

"""
Returns the fraction, by length, of streets in network 'G' which have 
existing bike path infrastructure.
"""
function ex_inf_percentage(g)
    ex_inf_length = 0
    total_length = 0
    nbr_of_edges = 0
    for (edge, edge_info) in edges(g)
        if !edge_info.blocked && edge_info.bike
            total_length += edge_info.length
            nbr_of_edges += 1
            if edge_info.ex_inf
                ex_inf_length += edge_info.length
            end
        end
    end
    return ex_inf_length / total_length, total_length / 1000, nbr_of_edges
end

cost(edge::Edge) = edge.cost[edge.bike_path_quality+1]
cost(node::Node) = node.cost[node.size+1] + node.cost_bike_sharing[node.bike_sharing+1]
cost(seg::Segment, edge::Edge) = seg.cost[edge.bike_path_quality+1]
cost(seg::Segment, node::Node) = seg.cost[node.size+1]

"""
Returns the cumulated cost if all edges in `edge_infra` and  `node_infra` where to receive bike infrastructure in graph `g`.
If `ex_inf==true`, edges with `ex_inf==true` are excluded.
"""
function total_cost(g, edge_infra, node_infra, ex_inf)
    total_cost = 0.0
    for (k, k_qual) in edge_infra
        edge = edges(g)[k]
        if !ex_inf || !(edge.bike_path_quality > edge.ex_inf_quality)
            total_cost += edge.cost[k_qual+1]
        end
    end
    for (k, (k_size_qual, k_bs_qual)) in node_infra
        node = nodes(g)[k]
        if !ex_inf || !(node.size > node.size_exinf)
            total_cost += node.cost[k_size_qual+1]
        end
        if !ex_inf || !(node.bike_sharing > node.bike_sharing_exinf)
            total_cost += node.cost_bike_sharing[k_bs_qual+1]
        end
    end
    return total_cost
end