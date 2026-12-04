"""
This type encapulates the individual properties of a traveler such as `speed` and
various penalties for different road- and intersection-types. All multiplicative penalties are unitless, all  additive penalties are measured in seconds.
"""
@kwdef struct Traveler
    "unique identifier for the traveler"
    id::Int
    "mode of traveler"
    mode::Int
    "fraction of trips done by this traveler for the given mode"
    fraction::Float64
    "speed of the traveler in m/s biking"
    bike_speed::Float64
    "speed of the traveler in m/s walking"
    walk_speed::Float64
    "speed of the traveler in m/s driving a car"
    car_speed::Float64
    "'true' if travelers is allowed to bike pre public transport usage, otherwise 'false'"
    pre_pt_bike::Bool
    "'true' if travelers is allowed to bike post public transport usage, otherwise 'false'"
    post_pt_bike::Bool
    "utility impact for riding along streets with (high) car traffic, indexed by the `car_traffic` of [`Edge`](@ref). (see [`car_traffic_impact`](@ref))"
    car_traffic_impact::Dict{Symbol,Float64}
    "utility impact for using protected bike path, indexed by the `bike_path` of [`Edge`](@ref). (see [`bike_infrastructure_impact`](@ref))"
    bike_infrastructure_impact::Dict{Int,Float64}
    "utility impact for using a street with low speed limit for cars. (see [`speed_limit_impact`](@ref))"
    speed_limit_impact::Dict{Int,Float64}
    "utility impact for the slope of streets. (see [`slope_penalty`](@ref))"
    slope_penalty::Dict{Float64,Float64}
    "time penalty for complex intersections. Indexed by `size` of [`Node`](@ref). (see [`intersection_impact`](@ref))"
    intersection_penalty::Dict{Int,Float64}
    "time penalty for switching to a shared bike. Indexed by `bike_sharing` of [`Node`](@ref). (see [`bike_sharing_impact`](@ref))"
    bike_sharing_start::Dict{Int,Float64}
    "time penalty for switching from a shared bike. Indexed by `bike_sharing` of [`Node`](@ref). (see [`bike_sharing_impact`](@ref))"
    bike_sharing_end::Dict{Int,Float64}
    "'true' if traveler is a cyclist, otherwise 'false'"
    bike::Bool    
    "'true' if traveler is allowed to use shared bikes, otherwise 'false'"
    bike_sharing::Bool
    "'true' if traveler drives a car, otherwise 'false'"
    car::Bool
    "'true' if traveler is allowed to use public transport, otherwise 'false'"
    public_transport::Bool
end

function Base.show(io::IO, ::MIME"text/plain", config::T) where {T<:Traveler}
    println(io, T)
    for field in fieldnames(T)
        println(io, "  ", field, ": ", getfield(config, field))
    end
end

######## How to write a Traveler to json #######
function clean_inf_dict(d::Dict{K,Float64}) where K
    return Dict(Symbol(k) => (isinf(v) ? (v > 0 ? "Infinity" : "-Infinity") : v) for (k, v) in d)
end

function Serde.SerJson.ser_value(::Type{Traveler}, ::Val{:bike_sharing_start}, v::Dict{Int,Float64})
    clean_inf_dict(v)
end

function Serde.SerJson.ser_value(::Type{Traveler}, ::Val{:bike_sharing_end}, v::Dict{Int,Float64})
    clean_inf_dict(v)
end

function Serde.SerJson.ser_value(::Type{Traveler}, ::Val{:bike_infrastructure_impact}, v::Dict{Int,Float64})
    clean_inf_dict(v)
end

function Serde.SerJson.ser_value(::Type{Traveler}, ::Val{:intersection_penalty}, v::Dict{Int,Float64})
    clean_inf_dict(v)
end

function Serde.SerJson.ser_value(::Type{Traveler}, ::Val{:slope_penalty}, v)
    return Dict(string(k) => v for (k, v) in v)
end

function Serde.SerJson.ser_value(::Type{Traveler}, ::Val{:speed_limit_impact}, v)
    return Dict(string(k) => v for (k, v) in v)
end

function Serde.SerJson.ser_value(::Type{Traveler}, ::Val{:bikepath_end_penalty}, v)
    return Dict(k => Dict(string(k2) => v2 for (k2, v2) in v) for (k, v) in v)
end