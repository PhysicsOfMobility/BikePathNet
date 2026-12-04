"""
A trip from `origin` to `destination`, taken by `number_of_users` travelers with a profile
specified by a [`Traveler`](@ref).
"""
struct Trip
    "unique id of the trip"
    id::Int
    "`id` of origin [`Node`](@ref)"
    origin::Int
    "`id` of destination [`Node`](@ref)"
    destination::Int
    "number of users taking the trip"
    number_of_users::Float64
    "profile of the travelers taking the trip"
    traveler::Traveler
    "time traveled in the base state"
    t_0::Float64
end

number_of_users(t::Trip) = t.number_of_users
trip_utility(trip::Trip, shortest_path_state) = -demand_weighted_distance(number_of_users(trip), shortest_path_state.felt_length[trip.destination])
trip_max_penalty(trip, shortest_path_state) = (trip.t_0 - shortest_path_state.felt_length[trip.destination]) / shortest_path_state.felt_length[trip.destination]

"""
A trip from `origin` to `destination`, taken in total by `total_number_of_users` travelers with a profile
specified by a [`Traveler`](@ref). The actual number of users changes, depending on the current felt length 
of the trip and the (felt) length of all other modes traveling between the same `origin` and `destination`.
"""
@kwdef mutable struct VariableTrip
    "unique id of the trip"
    id::Int
    "`id` of origin [`Node`](@ref)"
    origin::Int
    "`id` of destination [`Node`](@ref)"
    destination::Int
    "total number of users traveling between origin and destination"
    total_number_of_users::Float64
    "profile of the travelers taking the trip"
    traveler::Traveler
    "time traveled in the base state"
    t_0::Float64
    "mode specific constant"
    eta::Float64
    "marginal utility of travel time"
    beta::Float64
    "shifted log weight in the current state"
    log_p_t::Float64
    "log normalizer of the shifted current weights"
    log_p_t_norm::Float64
    "shifted log weight in the baseline state"
    log_p_0::Float64
    "log normalizer of the shifted baseline weights"
    log_p_0_norm::Float64
end

current_log_share(t::VariableTrip) = t.log_p_t - t.log_p_t_norm
reference_log_share(t::VariableTrip) = t.log_p_0 - t.log_p_0_norm

"""
Number of users taking the trip `trip` given the current trip weights and norm.
"""
@inline function number_of_users(t::VariableTrip)
    return t.traveler.fraction * t.total_number_of_users * exp(current_log_share(t))
end

"""
Calculate the reference weight for the given trip.
"""
reference_weight(t::VariableTrip) = exp(reference_log_share(t))

"""
Utility of the trip `trip` given the felt lengths in `shortest_path_state`. (if `trip::Trip` it is equivalent to the total felt length of the trip.)
"""
function trip_utility(trip::VariableTrip, shortest_path_state)
    N = trip.total_number_of_users
    N == 0 && return 0.0

    logw0 = reference_log_share(trip)

    logw0 <= 0 || throw(DomainError(logw0, "Baseline log share must be <= 0"))

    # A zero-baseline-share mode has no contribution under this formula.
    logw0 == -Inf && return 0.0

    logterm = relative_utility_logterm(trip, shortest_path_state.felt_length[trip.destination])

    # log(1 - w0 + w0*exp(change)), without forming w0 or exp(change).
    return -N * logaddexp(log1mexp(logw0), logterm)
end

function Base.show(io::IO, ::MIME"text/plain", trip::T) where {T<:Union{Trip,VariableTrip}}
    println(io, T)
    for field in fieldnames(T)
        println(io, "  ", field, ": ", getfield(trip, field))
    end
end

function parse_trips(path::String)
    demand_json = JSON.parsefile(path)
    demand_json = Dict(_parse_pair(k) => Dict(parse(Int, i) => l for (i, l) in v) for (k, v) in demand_json)
    filter!(p -> p[1][1] != p[1][2], demand_json)
    return demand_json
end
function parse_trips(path::String, travelers::Vector{Traveler}, ::Type{Trip})
    @assert length(unique(c.id for c in travelers)) == length(travelers) "all travelers must have unique ids"

    demand_json = JSON.parsefile(path)
    demand_json = Dict(_parse_pair(k) => Dict(parse(Int, i) => l for (i, l) in v) for (k, v) in demand_json)
    filter!(p -> p[1][1] != p[1][2], demand_json)
    return demand_json
end
function parse_trips(path::String, travelers::Vector{Traveler}, ::Type{VariableTrip})
    @assert length(unique(c.id for c in travelers)) == length(travelers) "all travelers must have unique ids"

    demand_json = JSON.parsefile(path)
    demand_json = Dict(_parse_pair(k) => v for (k, v) in demand_json)
    filter!(p -> p[1][1] != p[1][2], demand_json)
    return demand_json
end

"""
Loads the `json` file at `path` into a non-variable trip.

The json file is formatted as follows:
```json
{
    "(origin, destination)": {
        "traveler_id1": number_of_users1,
        "traveler_id2": number_of_users2,
        ...
    },
    ...
}
```
Where the `traveler_id` is the `id` of the [`Traveler`](@ref) taking the trip, given via the vector `travelers`.
"""
function load_trips(path::String, travelers::Vector{Traveler}, trip_type::Type{Trip})
    demand_json = parse_trips(path, travelers, trip_type)

    trips = Dict{Int,Vector{Trip}}()
    u_trip_id = 1
    for ((origin, destination), loads) in demand_json
        if !haskey(trips, origin)
            trips[origin] = Trip[]
        end
        for (traveler_id, load) in loads
            position = findfirst(c -> c.id == traveler_id, travelers)
            if !(load isa Number) 
                load = load["number_of_users"]
            end
            push!(trips[origin], Trip(u_trip_id, origin, destination, load, travelers[position], 0.0))
            u_trip_id += 1
        end
    end
    return trips
end

function save_trips(file::String, trips_dict::Dict{Int,Vector{Trip}})
    demand_dict = Dict()

    for (_, trips) in trips_dict
        for trip in trips
            od_pair = "($(trip.origin), $(trip.destination))"
            traveler_id = "$(trip.traveler.id)"
            if !haskey(demand_dict, od_pair)
                demand_dict[od_pair] = Dict(traveler_id => trip.number_of_users)
            else
                demand_dict[od_pair][traveler_id] = trip.number_of_users
            end
        end
    end
 
    mkpath(dirname(file))
    open(file, "w") do io
        print(io, to_pretty_json(demand_dict))
    end
end

"""
Loads the `json` file at `path` into a variable trip.

The json file is formatted as follows:
```json
{
    "(origin, destination)": {
        "number_of_users": number_of_users,
        "mode_id1": {"eta": eta1, "beta": beta1},
        "mode_id2": {"eta": eta2, "beta": beta2},
        ...
    },
    ...
}
```
Where the `mode_id` is the `mode` of the [`Traveler`](@ref) taking the trip, given via the vector `travelers`.
`eta` is their mode specific constant and `beta` their marginal utility of the travel time.
"""
function load_trips(path::String, travelers::Vector{Traveler}, trip_type::Type{VariableTrip})
    demand_json = parse_trips(path, travelers, trip_type)

    trips = Dict{Int,Vector{VariableTrip}}()
    u_trip_id = 1
    for ((origin, destination), demand_info) in demand_json
        if !haskey(trips, origin)
            trips[origin] = VariableTrip[]
        end
        for traveler in travelers
            mode_info = demand_info["$(traveler.mode)"]
            trip = VariableTrip(
                u_trip_id, origin, destination,
                demand_info["number_of_users"],
                traveler,
                0.0,                    # t_0
                mode_info["eta"],       # eta
                mode_info["beta"],      # beta
                0.0, 0.0, 0.0, 0.0,     # log_p_t, log_p_t_norm, log_p_0, log_p_0_norm
                )

            push!(trips[origin], trip)           
            u_trip_id += 1
        end
    end
    return trips
end

function save_trips(file::String, trips_dict::Dict{Int,Vector{VariableTrip}})
    demand_dict = Dict()

    for (_, trips) in trips_dict
        for trip in trips
            od_pair = "($(trip.origin), $(trip.destination))"
            mode_id = "$(trip.traveler.mode)"
            demand_info = Dict("eta" => trip.eta, "beta" => trip.beta)
            if !haskey(demand_dict, od_pair)
                demand_dict[od_pair] = Dict("number_of_users" => trip.total_number_of_users, mode_id => demand_info)
            else
                demand_dict[od_pair][mode_id] = demand_info
            end
        end
    end
 
    mkpath(dirname(file))
    open(file, "w") do io
        print(io, to_pretty_json(demand_dict))
    end
end