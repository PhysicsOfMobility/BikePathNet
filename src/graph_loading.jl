"""
Loads the `graphml` file at `path` into a `graphtype`.
"""
function load_graph(path, graphtype)
    g = open(path, "r") do io
        reader = EzXML.StreamReader(io)
        keys = Dict{String,Dict{String,String}}()
        for typ in reader
            if typ == EzXML.READER_ELEMENT
                elname = EzXML.nodename(reader)
                # extract all relevant keys
                if elname == "key"
                    attrs = EzXML.nodeattributes(reader)
                    keys[attrs["id"]] = attrs
                elseif elname == "graph"
                    # parse the first graph we come across
                    parsed_graph = parse_graph!(reader, keys, graphtype)
                    close(reader)
                    return parsed_graph
                end
            end
        end
    end
    return g
end


"""
Parses the `reader` into a graph of type `graphtype`.
`keys::Dict{String,Dict{String,String}}` map the `key` attributes of the nodes
and edges to the attributes of the `key` nodes.

Assumes current node of the `reader` to be the `graph` node, advances the reader.
"""
function parse_graph!(reader, keys, graphtype)
    g = graphtype()

    graph_data = Dict{String,String}()

    nodes = []
    edges = []

    current_depth = EzXML.nodedepth(reader)
    for typ in reader
        if typ == EzXML.READER_ELEMENT
            elname = EzXML.nodename(reader)
            if elname == "node"
                node_data = parse_node!(reader, keys)
                unsafe_add_node!(g, node_data...)
                push!(nodes, node_data[1])
            elseif elname == "edge"
                edge_data = parse_edge!(reader, keys)
                unsafe_add_edge!(g, edge_data...)
                push!(edges, edge_data[1])
            elseif elname == "data"
                data_key = reader["key"]
                keyname = keys[data_key]["attr.name"]
                graph_data[keyname] = EzXML.nodecontent(reader)
            else
                @warn "There is an unexpected $(elname) in your Graph."
            end
        end
        if current_depth >= EzXML.nodedepth(reader)
            break
        end
    end
    fix_edge_geometry_order!(g)

    return g
end

"""
Flips the direction of the edge-geometries in `g` such, that the first point in the line is the same
(closest to) as the source node of each edge. Does nothing if `g` does not contain edge geometries.
"""
fix_edge_geometry_order!(g::AbstractGraph) = g
function fix_edge_geometry_order!(g::SpatialGraph)
    for (k, e) in g.edge_geometry
        # kind of involved, but just to be sure...
        n1 = g.node_geometry[k[1]]
        n2 = g.node_geometry[k[2]]
        e1 = e[1]
        e2 = e[end]
        distmat = _distance_node_edge.([n1 n2], [e1, e2])
        if distmat[1, 1] == distmat[2, 2] == 0 && distmat[1, 2] == distmat[2, 1] != 0.0
        elseif distmat[1, 1] == distmat[2, 2] != 0 && distmat[1, 2] == distmat[2, 1] == 0.0
            reverse!(e)  # somehow the edges are loaded from destination to start?
        else
            @warn "Something went wrong when trying to establish wether to reverse the edgegeometry on edge $k (distmat=$distmat)"
        end
    end
    return g
end


_distance_node_edge(n, e) = sqrt((n.lon - e[1])^2 + (n.lat - e[2])^2)


"""
parsers the `reader` into a [`Node`](@ref) and some spatial information.
Assumes current node of the `reader` to be the `node` node.
"""
function parse_node!(reader, keys)
    id = parse(Int, reader["id"])

    node_dict = parse_data_dict!(reader, keys)

    intersection_dict = Dict(:large => 0, :medium => 1, :small => 2)
    layer_dict = Dict(:walk => (true, false, false), :bike => (false, true, false), :public_transport => (false, false, true))

    intersection_size = Symbol(get(node_dict, "intersection_size", "small"))
    intersection_size = intersection_dict[intersection_size]
    layer = Symbol(get(node_dict, "layer", "bike"))
    (walk, bike, public_transport) = layer_dict[layer]
    cost = parse_cost(get(node_dict, "cost", "(0.0, 0.0, 0.0)"))
    cost_bike_sharing = parse_cost(get(node_dict, "cost_bike_sharing", "(0.0, 0.0, 0.0)"))

    node = Node(
        id=id,
        size=intersection_size,
        size_exinf=intersection_size,
        bike_sharing=parse(Int, get(node_dict, "bike_sharing_station", "0")),
        bike_sharing_exinf=parse(Int, get(node_dict, "bike_sharing_station", "0")),
        blocked=parsebool(get(node_dict, "blocked", "false")),
        walk=walk,
        bike=bike,
        public_transport=public_transport,
        built_from_scratch=parsebool(get(node_dict, "from_scratch", "false")),
        cost=cost,
        cost_bike_sharing=cost_bike_sharing,
        seg_id=parse(Int, get(node_dict, "seg_id", "0")),
        edited=false,
    )
    geom = (
        lon=parse(Float64, node_dict["x"]),
        lat=parse(Float64, node_dict["y"])
    )

    return (node, geom)
end


"""
parsers the `reader` into an [`Edge`](@ref) and some spatial information.
Assumes current node of the `reader` to be the `edge` node.
"""
function parse_edge!(reader, keys)
    source = parse(Int, reader["source"])
    destination = parse(Int, reader["target"])

    edge_dict = parse_data_dict!(reader, keys)

    # read values needed multiple times
    street_length = parse(Float64, edge_dict["length"])
    street_type = Symbol(edge_dict["highway"])
    slope = parse(Float64, get(edge_dict, "grade", "0.0"))
    if haskey(edge_dict, "transfer_time")
        parsed_transfer_time = parse_transfer_time(edge_dict["transfer_time"])
    else
        parsed_transfer_time = Dict(-1 => 0.0)
    end
    cost = parse_cost(get(edge_dict, "cost", "(0.0, 0.0, 0.0)"))

    # create with default values where needed.
    edge = Edge(
        source=source,
        destination=destination,
        length=street_length,
        street_type=street_type,
        slope=slope,
        car_traffic=Symbol(get(edge_dict, "car_traffic", "none")),
        ex_inf=parsebool(edge_dict["ex_inf"]),
        ex_inf_quality=parse(Int, get(edge_dict, "bike_infrastructure", "0")),
        blocked=parsebool(get(edge_dict, "blocked", "false")),
        bike_path=true,  # This is set to the correct value when preparing for algorithm with config
        bike_path_quality=2,
        built_from_scratch=parsebool(get(edge_dict, "from_scratch", "false")),
        speed_limit=parse(Int, get(edge_dict, "maxspeed", "50")),
        walk=parsebool(get(edge_dict, "walk", "false")),
        bike=parsebool(get(edge_dict, "bike", "true")),
        car=parsebool(get(edge_dict, "car", "false")),
        public_transport=parsebool(get(edge_dict, "public_transport", "false")),
        transfer_time=parsed_transfer_time,
        cost=cost,
        seg_id=parse(Int, get(edge_dict, "seg_id", "0")),
        edited=false,  # This is set to the correct value when preparing for algoritm with config
    )

    geom = parse_linestring(edge_dict["geometry"])
    return (edge, geom)
end


"""
Parses the `data` nodes contained in the current `reader` into a `Dict{String, String}`,
using the `keys` which map the `data.key` attribute to human readable keys.
"""
function parse_data_dict!(reader, keys)
    data_dict = Dict{String,String}()

    current_depth = EzXML.nodedepth(reader)
    for typ in reader
        if typ == EzXML.READER_ELEMENT
            data_key = reader["key"]
            keyname = keys[data_key]["attr.name"]
            data_dict[keyname] = EzXML.nodecontent(reader)
        end
        if current_depth >= EzXML.nodedepth(reader)
            break
        end
    end
    return data_dict
end

"""
Adds the node `node` with geometry `geom` to the graph `g`, possibly overwriting preexisting data.
"""
function unsafe_add_node!(g::SegmentGraph, node::Node, geom) 
    unsafe_add_node!(g.graph, node, geom)
    if haskey(g.segments, node.seg_id)
        segment = g.segments[node.seg_id]
        push!(segment.nodes, node.id)
    else
        g.segments[node.seg_id] = Segment(node.seg_id, node.cost, 0, [node.id], Tuple{Int,Int}[])
    end
end
 
function unsafe_add_node!(g::Graph, node::Node, _)
    g.nodes[node.id] = node
end

function unsafe_add_node!(g::SpatialGraph, node::Node, geom)
    unsafe_add_node!(g.graph, node, geom)
    g.node_geometry[node.id] = geom
end

"""
Adds the edge `edge` with geometry `geom` to the graph `g`, not checking for data-integrity.
"""
function unsafe_add_edge!(g::SegmentGraph, edge::Edge, geom)
    unsafe_add_edge!(g.graph, edge, geom)
    if haskey(g.segments, edge.seg_id)
        segment = g.segments[edge.seg_id]
        push!(segment.edges, (edge.source, edge.destination))
        g.segments[edge.seg_id] = @set segment.length += edge.length
    else
        g.segments[edge.seg_id] = Segment(edge.seg_id, edge.cost, edge.length, [], [(edge.source, edge.destination)])
    end
end

function unsafe_add_edge!(g::Graph, edge::Edge, _)
    s = edge.source
    d = edge.destination

    g.edges[(s, d)] = edge

    if !(haskey(g.adjacency_lists, s))
        g.adjacency_lists[s] = Set()
    end
    push!(g.adjacency_lists[s], d)
end

function unsafe_add_edge!(g::SpatialGraph, edge::Edge, geom)
    unsafe_add_edge!(g.graph, edge, geom)
    g.edge_geometry[(edge.source, edge.destination)] = geom
end

function parse_cost(cost_string)
    cost_string = strip(cost_string)
    if startswith(cost_string, "(") && endswith(cost_string, ")")
        inner = cost_string[2:end-1]
        parts = strip.(split(inner, ","; keepempty=false))
        return Tuple(parse.(Float64, parts))
    else
        cost = parse(Float64, cost_string)
        return (cost, cost, cost)
    end
end

function parse_transfer_time(tt_string)
    valid_json = replace(tt_string, r"(?<!\.)\b\d+\b(?!\.)" => m -> "\"$(m)\"")
    tp_dict = JSON.parse(valid_json)
    return Dict(parse(Int, key) => value for (key, value) in tp_dict)
end

parsebool(string) = parse(Bool, lowercase(string))

function parse_linestring(line)
    @assert startswith(line, "LINESTRING")
    rx = r"\d+\.?\d*"
    values = [parse(Float64, m.match) for m in eachmatch(rx, line)]
    return Iterators.partition(values, 2) |> collect
end