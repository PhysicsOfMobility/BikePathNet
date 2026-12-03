"""
Utility penalty for the slope of the street.
"""
function slope_penalty(edge, traveler)
    if edge.slope < 0.0
        return minimum(v for (k, v) in traveler.slope_penalty if edge.slope <= k && k < 0.0; init=0.0)
    else
        return minimum(v for (k, v) in traveler.slope_penalty if edge.slope >= k && k >= 0; init=0.0)
    end
end

"""
Utility impact depending on the bike infrastructure quality. Uses the `bike_path_quality` of [`Edge`](@ref).
"""
function bike_infrastructure_impact(edge, traveler; check_bp=false)
    if check_bp && edge.bike_path
        return traveler.bike_infrastructure_impact[edge.bike_path_quality]
    else
        if edge.ex_inf && edge.bike_path
            return traveler.bike_infrastructure_impact[edge.ex_inf_quality]
        else
            return 0.0
        end
    end
end

"""
Utility impact of the bike infrastructure if the current quality level would be reduced by one. Uses the `bike_path_quality` of [`Edge`](@ref).
"""
function bike_infrastructure_change(edge, traveler)
    if edge.bike_path_quality > edge.ex_inf_quality
        return traveler.bike_infrastructure_impact[edge.bike_path_quality-1]
    else
        return traveler.bike_infrastructure_impact[edge.ex_inf_quality]
    end
end

"""
Utility penalty for the ammount of car traffic on the streets. Uses the `car_traffic` of [`Edge`](@ref).
"""
function car_traffic_impact(edge, traveler)
    return traveler.car_traffic_impact[edge.car_traffic]
end

"""
Utility penalty for the speed limit for cars on the streets. Uses the `speed_limit` of [`Edge`](@ref).
"""
function speed_limit_impact(edge, traveler)
    return minimum(v for (k, v) in traveler.speed_limit_impact if k >= edge.speed_limit; init=0.0)
end

"""
Additive time penalty for the size of intersections. Uses the `size` of [`Node`](@ref).
"""
function intersection_impact(node, traveler)
    return traveler.intersection_penalty[node.size]
end

# simpler access to the penalties
"""
Returns a named tuple containing all the additive time penalties.
"""
function time_penalties(node, traveler)
    return intersection_impact(node, traveler)
end

"""
Returns the product of all multiplicative time penalties.
"""
function length_penalty(current_edge, traveler)
    slope_p = slope_penalty(current_edge, traveler)
    infra_p = bike_infrastructure_impact(current_edge, traveler; check_bp=true)
    return 1 + slope_p + infra_p
end

"""
Returns the felt length of an `edge` for a given `traveler` with `utility_factor` and aggregated `time_penalty`.
"""
function felt_edge_length(edge, utility_factor, time_penalty, traveler)
    return ((weight(edge) * utility_factor) / traveler.speed) + time_penalty
end