"""
This type collects all the configuration-options for the main algorithm
(see [`core_algorithm`](@ref) and [`calculate_comparison_state`](@ref)).
"""
@kwdef struct AlgorithmConfig{T<:AbstractMinmode}
    "`true` if the bike paths should be built up from scratch, `false` if it should be removed."
    buildup::Bool
    "`true` if the existing bike infrastructure should be preserved, `false` if it should be overwritten."
    use_existing_infrastructure::Bool
    "Additional edges with exisiting infrastructure."
    add_exinf_edges::Dict{Tuple{Int, Int}, Int}
    "Additional nodes with exisiting infrastructure."
    add_exinf_nodes::Dict{Int, Tuple{Int, Int}}
    "`true` if blocked edges (streets on which no bike path is allowed to be built)
    should be preserved, `false` if they should be overwritten."
    use_blocked_infrastructure::Bool
    "Additional blocked edges."
    add_blocked_edges::Vector{Tuple{Int, Int}}
    "Additional blocked nodes."
    add_blocked_nodes::Vector{Int}
    "`true` if we use assume edges/nodes can be built from scratch, `false` otherwise."
    built_from_scratch::Bool
    "`true` if edge loads should be saved in the result of the algorithm, `false` otherwise."
    save_edge_loads::Bool
    "Whether loads should be calculated for `:edges` or `:nodes`."
    load_domain::Symbol
    "mode by which the algorithm chooses to find the next edge to add/remove (see [`AbstractMinmode`](@ref))."
    minmode::T
    "`true` if only trips with affected load > 0 should be recalculated, `false` if all trips should be recaluclated always."
    check_load::Bool
    "reference mode for mode choice fit"
    reference_mode::Int
end

function Base.show(io::IO, ::MIME"text/plain", config::T) where {T<:AlgorithmConfig}
    println(io, T)
    for field in fieldnames(T)
        println(io, "  ", field, ": ", getfield(config, field))
    end
end

# MARK: SerDe
function Serde.SerJson.ser_type(::Type{<:AlgorithmConfig}, v::T) where {T<:AbstractMinmode}
    minmode = split(split(string(T), '.')[end], "{")[1]
    data = Dict(String(f_name) => getfield(v, f_name) for f_name in fieldnames(T))
    return Dict("minmode" => minmode, "data" => data)
end

Serde.deser(::Type{<:AlgorithmConfig}, ::Type{<:AbstractMinmode}, data) = deser_minmode(Val(Symbol(data["minmode"])), data)

deser_minmode(::Val{:PureCyclists}, _) = PureCyclists()
deser_minmode(::Val{:CyclistsLengthNormed}, _) = CyclistsLengthNormed()
deser_minmode(::Val{:TotalDetour}, _) = TotalDetour()
deser_minmode(::Val{:TotalDetourPerLength}, _) = TotalDetourPerLength()
deser_minmode(::Val{:TotalDetourPerCost}, _) = TotalDetourPerCost()
deser_minmode(::Val{:TotalTravelTimeEstimation}, _) = TotalTravelTimeEstimation()
deser_minmode(::Val{:TotalTravelTimeEstimationCapped}, _) = TotalTravelTimeEstimationCapped()
deser_minmode(::Val{:TotalTravelTimeEstimationPerLength}, _) = TotalTravelTimeEstimationPerLength()
deser_minmode(::Val{:TotalTravelTimeEstimationCappedPerLength}, _) = TotalTravelTimeEstimationCappedPerLength()
deser_minmode(::Val{:TotalTravelTimeEstimationPerCost}, _) = TotalTravelTimeEstimationPerCost()
deser_minmode(::Val{:TotalTravelTimeEstimationCappedPerCost}, _) = TotalTravelTimeEstimationCappedPerCost()
deser_minmode(::Val{:TravelTimeBenefits}, _) = TravelTimeBenefits()
deser_minmode(::Val{:TravelTimeBenefitsPerCost}, _) = TravelTimeBenefitsPerCost()
deser_minmode(::Val{:TravelTimeBenefitsHealthBenefits}, _) = TravelTimeBenefitsHealthBenefits()
deser_minmode(::Val{:TravelTimeAndHealthBenefitsPerCost}, _) = TravelTimeAndHealthBenefitsPerCost()
function deser_minmode(::Val{:FixedOrderMinmode}, data)
    if typeof(data["data"]["order"][1]) <: Int
        FixedOrderMinmode(convert(Vector{Int}, data["data"]["order"]))
    elseif typeof(data["data"]["order"][1]) <: Vector
        FixedOrderMinmode([Int.(tuple(edge...)) for edge in data["data"]["order"]])
    else
        println("Order has to be an array of segments (Int) or edges (Vector).")
    end
end

function Serde.deser(::Type{Vector{Tuple{Int64, Int64}}}, vector)
    return [Int.(tuple(edge...)) for edge in vector]
end

function Serde.SerJson.ser_value(::Type{<:AlgorithmConfig}, ::Val{:add_exinf_edges}, val_dict)
    return Dict(string(k) => v for (k, v) in val_dict)
end
function Serde.SerJson.ser_value(::Type{<:AlgorithmConfig}, ::Val{:add_exinf_nodes}, val_dict)
    return Dict(string(k) => v for (k, v) in val_dict)
end

function Serde.deser(::Type{<:AlgorithmConfig}, ::Type{Dict{Tuple{Int, Int}, Int}}, val_dict)
    return Dict(_parse_pair(k) => Int(v) for (k, v) in val_dict)
end
function Serde.deser(::Type{<:AlgorithmConfig}, ::Type{Dict{Int, Tuple{Int, Int}}}, val_dict)
    return Dict(parse(Int, string(k)) => Int.(tuple(v...)) for (k, v) in val_dict)
end

function _parse_pair(k)
    k1, k2 = split(strip(string(k), ['(', ')', ' ']), ",")
    return (parse(Int, strip(k1)), parse(Int, strip(k2)))
end