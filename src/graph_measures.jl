"""
Returns the fraction, by length, of streets in network 'g' which have a bike
path, excluding ramps and blocked streets.
"""
function bike_path_percentage(g)
    bike_length = 0
    total_length = 0
    for (edge, edge_info) in edges(g)
        if !edge_info.blocked
            total_length += edge_info.length
            if edge_info.bike_path
                bike_length += edge_info.length
            end
        end
    end
    return bike_length / total_length
end

"""
Returns the fraction, by length, of streets in network 'g' which have 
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

"""
Returns the cumulated cost if all edges in `bike_paths` where to receive a bike path in graph `g`.
If `ex_inf==true`, edges with `ex_inf==true` are excluded.
"""
function total_cost(g, bike_paths, ex_inf)
    total_cost = 0.0
    for (k, k_qual) in bike_paths
        edge = edges(g)[k]
        if !ex_inf || !(edge.bike_path_quality > edge.ex_inf_quality)
            total_cost += edge.cost[k_qual+1]
        end
    end
    return total_cost
end