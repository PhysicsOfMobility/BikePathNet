"""
Node of a [`Graph`](@ref), [`SegmentGraph`](@ref) or [`SpatialGraph`](@ref)
which represents an intersection in the street network.
"""
@kwdef mutable struct Node
    "unique id of the node"
    id::Int
    "size/quality of the intersection"
    size::Int
    "size/quality of the existing intersection"
    size_exinf::Int
    "size/quality of the bike sharing station"
    bike_sharing::Int
    "size/quality of the existing bike sharing station"
    bike_sharing_exinf::Int
    "`true` if no infrastructure can be built at this node"
    blocked::Bool
    "`true` if the node is part of the walk layer, `false` otherwise"
    walk::Bool
    "`true` if the node is part of the bike layer, `false` otherwise"
    bike::Bool
    "`true` if the node is part of the public transport layer, `false` otherwise"
    public_transport::Bool
    "`true` if the node is built from scratch, `false` otherwise"
    built_from_scratch::Bool
    "cost of building different levels of bike infrastructure at this node, index by quality level + 1"
    cost::NTuple{3,Float64}
    "cost of building different levels of bike sharing infrastructure at this node, index by quality level + 1"
    cost_bike_sharing::NTuple{3,Float64}
    "id of the segment the edge belongs to (only used with the [`SegmentGraph`](@ref))"
    seg_id::Int
    "`true` if this node has already been considered for a bike infrastructure addition/removal, `false` otherwise"
    edited::Bool
end

"""
Edge of a [`Graph`](@ref), [`SegmentGraph`](@ref) or [`SpatialGraph`](@ref)
which represents a directed street in the street network.
"""
@kwdef mutable struct Edge
    "source id of the street"
    source::Int
    "destination id of the street"
    destination::Int
    "physical length of the street in meters"
    length::Float64
    "type of the street (e.g. `:residential`, `:primary`)"
    street_type::Symbol
    "slope of the street in percent (rise over run)"
    slope::Float64
    "amount of car traffic along the edge"
    car_traffic::Symbol
    "`true` if there is existing bike infrastructure on this edge, `false` otherwise"
    ex_inf::Bool
    "quality of the existing bike infrastructure on this edge"
    ex_inf_quality::Int
    "`true` if no infrastructure can be built on this edge, `false` otherwise"
    blocked::Bool
    "`true` if there exists a bike path along this edge, `false` otherwise"
    bike_path::Bool
    "quality of bike infrastructure on this edge"
    bike_path_quality::Int
    "`true` if the edge is built from scratch, `false` otherwise"
    built_from_scratch::Bool
    "speed limit along the edge in km/h"
    speed_limit::Int
    "`true` if people can walk along the edge, `false` otherwise"
    walk::Bool
    "`true` if people can cycle along the edge, `false` otherwise"
    bike::Bool
    "`true` if people can drive a car along the edge, `false` otherwise"
    car::Bool
    "`true` if this edge represents a public transport segment, `false` otherwise"
    public_transport::Bool
    "transfer time when transferring to or inside public transport, indexed by destination node id of the edge we turn on"
    transfer_time::Dict{Int,Float64}
    "cost of building different levels of bike infrastructure along this edge, index by quality level + 1"
    cost::NTuple{3,Float64}
    "id of the segment the edge belongs to (only used with the [`SegmentGraph`](@ref))"
    seg_id::Int
    "`true` if this edge has already been considered for a bike path addition/removal, `false` otherwise"
    edited::Bool
end

"""
Connected run of edges which are supposed to be built together.
"""
struct Segment
    "unique id of the segment"
    id::Int
    "cost of building this segment"
    cost::NTuple{3,Float64}
    "physical length of the segment in meters"
    length::Float64
    "nodes which are part of the segment"
    nodes::Vector{Int}
    "edges which are part of the segment"
    edges::Vector{Tuple{Int,Int}}
end

function Base.show(io::IO, ::MIME"text/plain", thing::T) where {T<:Union{Node,Edge,Segment}}
    println(io, T)
    for field in fieldnames(T)
        println(io, "  ", field, ": ", getfield(thing, field))
    end
end

##### Simple graph #######
"""
Graph representing a simple street network.
"""
struct Graph <: AbstractGraph
    "intersections of network"
    nodes::Dict{Int,Node}
    "outbound (directed) adjacency between nodes"
    adjacency_lists::Dict{Int,Set{Int}}
    "streets (edges) between the intersections (nodes)"
    edges::Dict{Tuple{Int,Int},Edge}
end

"Empty constructor for a [`Graph`](@ref)."
Graph() = Graph(Dict(), Dict(), Dict())

nv(g::Graph) = length(g.nodes)
ne(g::Graph) = length(g.edges)
nodes(g::Graph) = g.nodes
edges(g::Graph) = g.edges

neighbours(g::Graph, node) = g.adjacency_lists[node]

##### Segment graph #######
"""
Graph representing a simple street network with segments which are beeing built/removed together.
"""
struct SegmentGraph <: AbstractGraph
    "holding the underlying graph structure"
    graph::Graph
    "segments of the network indexed by their id"
    segments::Dict{Int,Segment}
end
"Empty constructor for a [`SegmentGraph`](@ref)."
SegmentGraph() = SegmentGraph(Graph(), Dict())

nv(g::SegmentGraph) = nv(g.graph)
ne(g::SegmentGraph) = ne(g.graph)
nodes(g::SegmentGraph) = nodes(g.graph)
edges(g::SegmentGraph) = edges(g.graph)

neighbours(g::SegmentGraph, node) = neighbours(g.graph, node)

##### Spatial graph #######
"""
Graph representing a street network with spatial information about the nodes and edges,
useful for visualization.
"""
struct SpatialGraph{G<:AbstractGraph}
    "underlying graph structure"
    graph::G
    "coordinates of nodes indexed by node id"
    node_geometry::Dict{Int,Any}
    "coordinates of edge-geometry indexed by source and destination node id"
    edge_geometry::Dict{Tuple{Int,Int},Any}
end
"""
    SpatialGraph{G<:BikePathNet.AbstractGraph}()
Empty constructor for a [`SpatialGraph`](@ref).
"""
SpatialGraph{T}() where {T<:AbstractGraph} = SpatialGraph(T(), Dict{Int,Any}(), Dict{Tuple{Int,Int},Any}())

nv(g::SpatialGraph) = nv(g.graph)
ne(g::SpatialGraph) = ne(g.graph)

function Base.show(io::IO, ::MIME"text/plain", g::T) where {T<:Union{Graph,SegmentGraph,SpatialGraph}}
    println(io, T, " with ", nv(g), " nodes and ", ne(g), " edges.")
end