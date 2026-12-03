# ============================================================
# SETTINGS
# ============================================================
"""
Settings for optimization and convergence acceptance.
Travel times are used in seconds, so `gamma` is a per-second value.
"""
@kwdef struct OptimizerSettings
    maxiter::Int = 10_000
    ftol::Float64 = 1e-10
    gtol::Float64 = 1e-7
    maxcor::Int = 20
    accept_gtol::Float64 = 1e-6
    accept_ftol::Float64 = 1e-10
    max_restart_rounds::Int = 2
    polish_iterations::Int = 3
    time_divisor::Float64 = 1000.0          # internal time unit = seconds / time_divisor
    # Bounds and start value refer to the INTERNAL scale (gamma per `time_divisor` seconds)
    gamma_bounds::Tuple{Float64,Float64} = (-50.0, 0.0)
    zone_bounds::Tuple{Float64,Float64} = (-10.0, 10.0)
    gamma_start::Float64 = -1.0             # was -1e-3 per second
end

function Base.show(io::IO, ::MIME"text/plain", optim_setting::T) where {T<:OptimizerSettings}
    println(io, T)
    for field in fieldnames(T)
        println(io, "  ", field, ": ", getfield(optim_setting, field))
    end
end

function Serde.deser(::Type{OptimizerSettings}, ::Type{Tuple{Float64,Float64}}, v::AbstractVector)
    return (Float64(v[1]), Float64(v[2]))
end

"""
Settings for the whole fitting process.
"""
@kwdef struct FitConfiguration
    "name of experiment for logging and saving"
    save::String
    "settings for the optimizer"
    optimizer_settings::OptimizerSettings
    "ridge parameter for the optimization"
    ridge::Float64
    "reference traveler mode for fitting"
    reference_mode::Int
    "names of the different travel modes"
    mode_names::Vector{String}
    "if the analysis report of the fit should be computed"
    compute_analysis_report::Bool
    compute_vcov::Bool
    verify_hessian::Bool
    "number (rows/columns) of demand zones"
    number_of_demand_zones::Int
    "path to the travel time sheets file, relative to `datadir(...)`."
    travel_time_file::Vector{String}
    "path to the demand sheets file, relative to `datadir(...)`."
    demand_file::Vector{String}
    "path to the distances sheets file, relative to `datadir(...)`."
    distances_file::Vector{String}
    "path to the output dir, relative to `datadir(...)`."
    output_dir::Vector{String}
    "directory for the report files, relative to `datadir(...)`."
    report_dir::Vector{String}
    "path to the log file, relative to `datadir(...)`. Empty vector if no log file is used."
    log_file::Vector{String}
end

function Base.show(io::IO, ::MIME"text/plain", fit_config::T) where {T<:FitConfiguration}
    println(io, T)
    for field in fieldnames(T)
        println(io, "  ", field, ": ", getfield(fit_config, field))
    end
end

#### saving and loading ####
"""
Write an [`FitConfiguration`](@ref) to the `json` file at `file`.
"""
function save_fit_configuration(file, fit_config::FitConfiguration)
    mkpath(dirname(file))
    open(file, "w") do io
        print(io, to_pretty_json(fit_config))
    end
end

"""
Load the `json` file at `file` into an [`FitConfiguration`](@ref).
"""
function load_fit_configuration(file)
    data = JSON.parsefile(file)
    return Serde.deser(FitConfiguration, data)
end

# ============================================================
# RESULT STRUCTS
# ============================================================

"""
Container incorporating all parameters for a simple mode choice model.
The `mode_specific_constants` and `travel_time_coefficients` are both vectors,
where entry k corresponds to the parameter value for mode k.
V_{od, k} = eta_k + gamma_k * x_{od, k}
"""
struct BasicModeChoiceParameters <: ModeChoiceParameters
    mode_specific_constants::Vector{Float64}
    travel_time_coefficients::Vector{Float64}
end

"""
Container for the advanced model. `zone_specific_mode_constants` is a matrix
E[k, n] (mode k, zone n; zones of the same parameter group share values,
rows of the reference mode are zero). `travel_time_coefficients` is a vector
with entry k for mode k.
V_{od, k} = E[k, o] + E[k, d] + gamma_k * x_{od, k}
"""
struct AdvancedModeChoiceParameters <: ModeChoiceParameters
    zone_specific_mode_constants::Matrix{Float64}
    travel_time_coefficients::Vector{Float64}
    zone_mapping::Dict{Int,Int}
end

function Base.show(io::IO, ::MIME"text/plain", mode_choice_parameter::T) where {T<:ModeChoiceParameters}
    println(io, T)
    for field in fieldnames(T)
        println(io, "  ", field, ": ", getfield(mode_choice_parameter, field))
    end
end

function Serde.SerJson.ser_value(::Type{AdvancedModeChoiceParameters}, ::Val{:zone_specific_mode_constants}, m::AbstractMatrix)
    return [collect(m[k, :]) for k in axes(m, 1)]
end

function Serde.SerJson.ser_value(::Type{AdvancedModeChoiceParameters}, ::Val{:zone_mapping}, d::AbstractDict)
    return Dict(string(k) => v for (k, v) in d)
end

function Serde.deser(::Type{AdvancedModeChoiceParameters}, ::Type{Matrix{Float64}}, rows::AbstractVector)
    # rows: K vectors of length N  ->  K×N matrix
    return permutedims(reduce(hcat, [Float64.(r) for r in rows]))
end

function Serde.deser(::Type{AdvancedModeChoiceParameters}, ::Type{Dict{Int,Int}}, d::AbstractDict)
    return Dict{Int,Int}(parse(Int, string(k)) => Int(v) for (k, v) in d)
end

#### saving and loading ####
"""
Write an [`ModeChoiceParameters`](@ref) to the `json` file at `file`.
"""
function save_mode_choice_parameters(file, mode_choice_parameter::ModeChoiceParameters)
    mkpath(dirname(file))
    open(file, "w") do io
        print(io, to_pretty_json(mode_choice_parameter))
    end
end

"""
Load the `json` file at `file` into an [`BasicModeChoiceParameters`](@ref).
"""
function load_mode_choice_parameters(file, mode_choice_model::Type{<:ModeChoiceParameters})
    data = JSON.parsefile(file)
    return Serde.deser(mode_choice_model, data)
end

"""Structural identifiability statistics of the travel time predictor of one mode."""
struct StructuralRow
    mode::String
    mean::Float64
    std::Float64
    min::Float64
    max::Float64
    n_unique::Int
    gamma_identifiable::Bool
end

"""Estimates, standard errors, test statistics and bounds in packed parameter order."""
struct ParameterInference
    names::Vector{String}
    estimates::Vector{Float64}
    se::Vector{Float64}
    t_values::Vector{Float64}
    p_values::Vector{Float64}
    lower::Vector{Float64}
    upper::Vector{Float64}
    at_bound::Vector{Bool}
end

"""One L-BFGS round."""
struct RestartRecord
    round::Int
    nit::Int
    stop::String
    nll::Float64          # per person
    last_step::Float64    # relative NLL improvement vs. previous round
    gmax::Float64         # max |projected gradient|
end

"""One Newton polish iteration."""
struct PolishRecord
    iter::Int
    gmax::Float64
    nll::Float64
end

"""Optimization history and convergence diagnostics."""
struct OptimizationSummary
    restarts::Vector{RestartRecord}
    polish::Vector{PolishRecord}
    stop_reason::String
    n_rounds::Int
    gmax_lbfgs::Float64
    gmax_final::Float64
    grad_norm::Float64
    grad_rms::Float64
    grad_max_index::Int
    grad_max_at_bound::Bool
    n_at_bound::Int
    newton_step_ratio::Float64                  # max |dtheta| / SE
    decrement_lbfgs::Tuple{Float64,Float64}     # (per person, total LL units)
    decrement_polish::Tuple{Float64,Float64}
end

"""Hessian-based curvature diagnostics."""
struct CurvatureSummary
    eigenvalues::Vector{Float64}
    condition_number::Float64
    n_free::Int
    lambda_min::Float64             # smallest positive eigenvalue on free parameters
    condition_free::Float64
    gtol_derived::Float64
    correlation::Matrix{Float64}    # 0x0 if not requested
end

"""Pearson dispersion."""
struct DispersionResult
    total::Float64
    per_mode::Vector{Float64}
    df::Int
    n_cells::Int
end

"""Aggregate fit metrics."""
struct ModelMetrics
    loglikelihood::Float64
    nll::Float64
    nll_per_person::Float64
    weighted_rmse::Float64
    mae::Float64
    bic::Float64
    n_od::Int
    total_demand::Float64
    market_obs::Vector{Float64}
    market_pred::Vector{Float64}
end

"""Comparison with the equal-shares null model and the constants-only model."""
struct GoodnessOfFit
    ll_null_equal::Float64
    ll_constants_only::Float64
    rho2_null::Float64
    rho2_constants::Float64
    lr::Float64
    lr_df::Int
    lr_p::Float64
    p_geom::Float64
    p_geom_null::Float64
    p_geom_constants::Float64
    dispersion::DispersionResult
end

"""Zone grouping: zones below the demand threshold share one parameter group."""
struct ZoneGrouping
    zone_to_group::Vector{Int}      # length n_zones
    n_groups::Int
    zone_demand::Vector{Float64}    # origin + destination role sum
    out_demand::Vector{Float64}
    in_demand::Vector{Float64}
    group_demand::Vector{Float64}
    keep::Vector{Bool}
    collective_group::Int           # 0 if no collective group exists
    collective_trips::Float64       # unique trips touching the collective group
    min_zone_demand::Float64
end

"""
Estimation result for the basic model.
`se_eta` / `se_gamma` are aligned with the parameter vectors (`NaN` for the
reference-mode constant and for modes without an identifiable `gamma`).
`vcov` is the covariance matrix in packed parameter order (eta | gamma).
"""
struct BasicModeChoiceFit
    parameters::BasicModeChoiceParameters
    se_eta::Vector{Float64}
    se_gamma::Vector{Float64}
    vcov::Matrix{Float64}
    loglikelihood::Float64
    n_trips::Float64
    n_od_pairs::Int
    n_parameters::Int
    reference_mode::Int
    converged::Bool
    optim_result::Any
    # --- reporting data ---
    mode_names::Vector{String}
    scale::Float64
    structural::Vector{StructuralRow}
    inference::ParameterInference
    optimization::OptimizationSummary
    curvature::CurvatureSummary
    metrics::ModelMetrics
    goodness::GoodnessOfFit
end

"""
Estimation result for the advanced model. `se_zone_constants` is a `K x N`
matrix aligned with `zone_specific_mode_constants`; rows of the reference mode
are `NaN`. `vcov` is only stored when `compute_vcov = true`, otherwise it is a
`0 x 0` matrix (the same holds for `curvature.correlation`).
"""
struct AdvancedModeChoiceFit
    parameters::AdvancedModeChoiceParameters
    se_zone_constants::Matrix{Float64}
    se_gamma::Vector{Float64}
    vcov::Matrix{Float64}
    loglikelihood::Float64
    n_trips::Float64
    n_od_pairs::Int
    n_parameters::Int
    reference_mode::Int
    ridge::Float64
    converged::Bool
    optim_result::Any
    # --- reporting data ---
    mode_names::Vector{String}
    scale::Float64
    grouping::ZoneGrouping
    structural::Vector{StructuralRow}
    inference::ParameterInference
    optimization::OptimizationSummary
    curvature::CurvatureSummary
    metrics::ModelMetrics
    goodness::GoodnessOfFit
end

"""Prepared estimation data (one row per used OD pair)."""
struct PreparedData
    times::Matrix{Float64}      # seconds, 0 for unavailable modes
    counts::Matrix{Float64}
    avail::Matrix{Bool}
    dist_ref::Vector{Float64}
    origin_idx::Vector{Int}     # zone positions 1..n_zones
    dest_idx::Vector{Int}
    n_zones::Int
end

# ============================================================
# XLSX READING (XLSX.jl)
# ============================================================

_num(v) = (v isa Number && !(v isa Bool)) ? Float64(v) : NaN

"""Read all mode sheets of a workbook as numeric matrices (header row/column
included, NaN for empty or non-numeric cells), cropped/padded to
`(scan_max+1) x (scan_max+1)`. Assumes the used range starts at A1."""
function _read_workbook(file::AbstractString, mode_names; scan_max::Int = 2000)
    xf = XLSX.readxlsx(file)
    out = Dict{String,Matrix{Float64}}()
    R = scan_max + 1
    for mode in mode_names
        raw = XLSX.getdata(xf[mode])
        M = fill(NaN, R, R)
        for j in 1:min(size(raw, 2), R), i in 1:min(size(raw, 1), R)
            M[i, j] = _num(raw[i, j])
        end
        out[mode] = M
    end
    return out
end

"""Read the travel time, demand and distance workbooks once."""
function load_raw_sheets(travel_file, demand_file, distance_file;
                         mode_names = ["pedestrian", "bike", "car"], scan_max::Int = 2000)
    return (travel   = _read_workbook(travel_file, mode_names; scan_max),
            demand   = _read_workbook(demand_file, mode_names; scan_max),
            distance = _read_workbook(distance_file, mode_names; scan_max))
end

"""
Determine the zone block size `n`: all matrices and modes must have identical
IDs in header row and column, and no gaps off the diagonal.
Returns `(n, zone_ids)`.
"""
function detect_zone_block(raw; mode_names = ["pedestrian", "bike", "car"], scan_max::Int = 2000)
    scans = Tuple{String,Vector{Float64},Vector{Float64},BitMatrix}[]
    for (wb, label) in ((raw.travel, "travel"), (raw.demand, "demand"), (raw.distance, "distance"))
        for mode in mode_names
            M = wb[mode]
            push!(scans, ("$label/$mode", M[2:end, 1], M[1, 2:end], .!isnan.(M[2:end, 2:end])))
        end
    end

    ref_row, ref_col = scans[1][2], scans[1][3]
    ok = trues(scan_max)
    nonempty_all = trues(scan_max, scan_max)
    for (label, rh, ch, ne) in scans
        good = (.!isnan.(rh)) .& (rh .== ref_row) .& (ch .== ref_col) .& (rh .== ch)
        bad_i = findfirst(!, good)
        bad_i === nothing || @warn "ID problem" label position = bad_i
        ok .&= good
        nonempty_all .&= ne
    end

    first_bad = findfirst(!, ok)
    n_ids = first_bad === nothing ? scan_max : first_bad - 1

    bad = .!nonempty_all
    for i in 1:scan_max
        bad[i, i] = false
    end
    pairs = findall(bad)
    n_data = isempty(pairs) ? scan_max : minimum(max(c[1], c[2]) for c in pairs) - 1

    n = min(n_ids, n_data)
    @info "Zone block" valid_ids = n_ids gapless_data = n_data n
    n < 2 && error("No valid zone block found.")
    ids = Int.(round.(ref_row[1:n]))
    length(unique(ids)) == n || error("Zone IDs in the selected block are not unique.")
    return n, ids
end

"""Extract the `n x n` blocks into `n x n x K` arrays (travel, demand, distance)."""
function load_all_data(raw, n::Int; mode_names = ["pedestrian", "bike", "car"])
    K = length(mode_names)
    travel, demand, distance = (Array{Float64}(undef, n, n, K) for _ in 1:3)
    for (k, mode) in enumerate(mode_names)
        travel[:, :, k]   = raw.travel[mode][2:n+1, 2:n+1]
        demand[:, :, k]   = raw.demand[mode][2:n+1, 2:n+1]
        distance[:, :, k] = raw.distance[mode][2:n+1, 2:n+1]
    end
    return travel, demand, distance
end

"""Select used OD pairs and build the estimation arrays.
The diagonal (intrazonal entries) of all three arrays is set to 0 on a copy,
so empty diagonal cells (`NaN`) are accepted and intrazonal pairs are never used."""
function prepare_data(travel, demand, distance)
    n, _, K = size(travel)

    # work on copies so the caller's arrays are not mutated
    travel   = copy(travel)
    demand   = copy(demand)
    distance = copy(distance)
    for i in 1:n
        travel[i, i, :]   .= 0.0    # 0 -> mode unavailable
        demand[i, i, :]   .= 0.0    # no demand -> pair is not used
        distance[i, i, :] .= 0.0    # 0 is ignored by the reference distance filter (d > 0)
    end

    all(isfinite, demand) || error("Demand matrices contain NaN or inf.")
    any(<(0), demand) && error("Demand matrices contain negative values.")

    avail_full = isfinite.(travel) .& (travel .> 0)
    total = dropdims(sum(demand; dims = 3); dims = 3)
    used = (total .> 0) .& dropdims(any(avail_full; dims = 3); dims = 3)
    idx = findall(used)
    N = length(idx)

    times, counts, dist = (Matrix{Float64}(undef, N, K) for _ in 1:3)
    avail = Matrix{Bool}(undef, N, K)
    for (r, ci) in enumerate(idx), k in 1:K
        a = avail_full[ci, k]
        avail[r, k] = a
        times[r, k] = a ? travel[ci, k] : 0.0
        counts[r, k] = a ? demand[ci, k] : 0.0
        dist[r, k] = distance[ci, k]
    end

    # Reference distance: minimum over modes with a valid distance
    dist_ref = [begin
                    v = filter(d -> isfinite(d) && d > 0, view(dist, i, :))
                    isempty(v) ? Inf : minimum(v)
                end for i in 1:N]
    bad = .!isfinite.(dist_ref)
    if any(bad)
        @warn "OD pairs without valid distance -> median fallback" count = count(bad)
        dist_ref[bad] .= median(dist_ref[.!bad])
    end

    return PreparedData(times, counts, avail, dist_ref,
                        [c[1] for c in idx], [c[2] for c in idx], n)
end

# ============================================================
# STRUCTURAL IDENTIFIABILITY
# ============================================================

"""Check per mode whether the travel time predictor varies enough to identify `gamma`."""
function structural_diagnosis(x, avail; mode_names = ["pedestrian", "bike", "car"], ident_rel_tol = 1e-8)
    rows = StructuralRow[]
    for (k, mode) in enumerate(mode_names)
        col = x[avail[:, k], k]
        if isempty(col)
            push!(rows, StructuralRow(mode, NaN, NaN, NaN, NaN, 0, false))
            continue
        end
        sd = std(col; corrected = false)
        scale = max(1.0, mean(abs, col))
        push!(rows, StructuralRow(mode, mean(col), sd, minimum(col), maximum(col),
                                  length(unique(round.(col; digits = 10))),
                                  sd > ident_rel_tol * scale))
    end
    return rows, [r.gamma_identifiable for r in rows]
end

# ============================================================
# ZONE GROUPING
# ============================================================

"""Group zones by role sum (origin + destination demand); zones below `min_zone_demand`
form one collective group."""
function build_zone_grouping(origin_idx, dest_idx, od_demand, n_zones::Int;
                             min_zone_demand::Float64 = 500.0)
    out_dem = zeros(n_zones); in_dem = zeros(n_zones)
    for i in eachindex(od_demand)
        out_dem[origin_idx[i]] += od_demand[i]
        in_dem[dest_idx[i]] += od_demand[i]
    end
    zone_dem = out_dem .+ in_dem
    isapprox(sum(zone_dem), 2 * sum(od_demand)) ||
        error("Role sum differs from 2 x total demand.")

    keep = zone_dem .>= min_zone_demand
    n_keep = count(keep)
    has_cat = !all(keep)
    mapping = zeros(Int, n_zones)
    mapping[keep] .= 1:n_keep
    has_cat && (mapping[.!keep] .= n_keep + 1)
    G = n_keep + Int(has_cat)

    group_dem = zeros(G)
    for z in 1:n_zones
        group_dem[mapping[z]] += zone_dem[z]
    end
    cat = has_cat ? G : 0
    cat_trips = 0.0
    if has_cat
        for i in eachindex(od_demand)
            if mapping[origin_idx[i]] == cat || mapping[dest_idx[i]] == cat
                cat_trips += od_demand[i]
            end
        end
    end
    return ZoneGrouping(mapping, G, zone_dem, out_dem, in_dem, group_dem,
                        collect(keep), cat, cat_trips, min_zone_demand)
end

# ============================================================
# MODEL SPECIFICATION (internal)
# ============================================================

"""
Internal estimation specification. Utility:
    V_k = eta_k + gamma_k * x_k                          (no zones)
    V_k = zeta_k[g(o)] + zeta_k[g(d)] + gamma_k * x_k    (with zones, no eta)
The reference mode has neither `eta` nor zone offsets.
"""
struct ModelSpec
    x::Matrix{Float64}
    counts::Matrix{Float64}
    avail::Matrix{Bool}
    free_gamma::Vector{Bool}
    zone_o::Vector{Int}
    zone_d::Vector{Int}
    n_group::Int
    use_zones::Bool
    ridge::Float64
    bound_tol::Float64
    reference_mode::Int
    settings::OptimizerSettings
    mode_names::Vector{String}
    eta_idx::Vector{Int}
    gamma_idx::Vector{Int}
    nonref::Vector{Int}
    scale::Float64
    total::Vector{Float64}
end

function ModelSpec(x, counts, avail, free_gamma;
                   zone_o = Int[], zone_d = Int[], n_group::Int = 0, ridge::Float64 = 0.0, bound_tol=1e-9,
                   reference_mode::Int = 4,
                   settings::OptimizerSettings = OptimizerSettings(),
                   mode_names = ["pedestrian", "bike", "car"])
    K = size(x, 2)
    use_zones = !isempty(zone_o)
    use_zones && n_group < 2 && error("Zone model requires at least 2 parameter groups.")
    nonref = [k for k in 1:K if k != reference_mode]
    return ModelSpec(Matrix{Float64}(x), Matrix{Float64}(counts), Matrix{Bool}(avail),
                     collect(Bool, free_gamma), collect(Int, zone_o), collect(Int, zone_d),
                     n_group, use_zones, Float64(ridge), bound_tol, reference_mode, settings,
                     collect(String, mode_names),
                     use_zones ? Int[] : nonref, findall(free_gamma), nonref,
                     max(sum(counts), 1.0), vec(sum(counts; dims = 2)))
end

n_zone_params(s::ModelSpec) = s.use_zones ? length(s.nonref) * s.n_group : 0
n_parameters(s::ModelSpec) = length(s.eta_idx) + length(s.gamma_idx) + n_zone_params(s)

function parameter_names(s::ModelSpec)
    names = ["eta_$(s.mode_names[k])" for k in s.eta_idx]
    append!(names, ["gamma_$(s.mode_names[k])" for k in s.gamma_idx])
    if s.use_zones
        for k in s.nonref, g in 1:s.n_group
            push!(names, "zeta_$(s.mode_names[k])_z$g")
        end
    end
    return names
end

function parameter_bounds(s::ModelSpec)
    lo = [fill(-Inf, length(s.eta_idx));
          fill(s.settings.gamma_bounds[1], length(s.gamma_idx));
          fill(s.settings.zone_bounds[1], n_zone_params(s))]
    hi = [fill(Inf, length(s.eta_idx));
          fill(s.settings.gamma_bounds[2], length(s.gamma_idx));
          fill(s.settings.zone_bounds[2], n_zone_params(s))]
    return lo, hi
end

pack_start(s::ModelSpec) =
    [zeros(length(s.eta_idx));
     fill(s.settings.gamma_start, length(s.gamma_idx));
     zeros(n_zone_params(s))]

"""Split the packed parameter vector into `eta` (K), `gamma` (K) and `zeta` (K x n_group)."""
function unpack_parameters(s::ModelSpec, z::AbstractVector{<:Real})
    K = size(s.x, 2)
    eta = zeros(K); gamma = zeros(K)
    n_eta = length(s.eta_idx); n_gam = length(s.gamma_idx)
    eta[s.eta_idx] = z[1:n_eta]
    gamma[s.gamma_idx] = z[n_eta+1:n_eta+n_gam]
    pos = n_eta + n_gam
    if s.use_zones
        G = s.n_group
        zeta = zeros(K, G)
        for (i, k) in enumerate(s.nonref)
            zeta[k, :] = z[pos+(i-1)*G+1 : pos+i*G]
        end
    else
        zeta = zeros(K, 0)
    end
    return eta, gamma, zeta
end

# ============================================================
# UTILITIES AND PROBABILITIES
# ============================================================

"""Utilities V (N x K); `zeta` is only used if `use_zones`."""
function utilities(s::ModelSpec, eta, gamma, zeta, x, zo, zd)
    V = x .* gamma' .+ eta'
    if s.use_zones
        V .+= zeta[:, zo]' .+ zeta[:, zd]'
    end
    return V
end

"""Row-wise softmax over available modes. Returns `(P, logP)`, zero for unavailable modes."""
function softmax_rows(V::AbstractMatrix, avail::AbstractMatrix{Bool})
    N, K = size(V)
    P = zeros(N, K); L = zeros(N, K)
    @inbounds for i in 1:N
        m = -Inf
        for k in 1:K
            if avail[i, k] && V[i, k] > m
                m = V[i, k]
            end
        end
        isfinite(m) || continue
        acc = 0.0
        for k in 1:K
            avail[i, k] && (acc += exp(V[i, k] - m))
        end
        logacc = log(acc)
        for k in 1:K
            if avail[i, k]
                shifted = V[i, k] - m
                L[i, k] = shifted - logacc
                P[i, k] = exp(shifted) / acc
            end
        end
    end
    return P, L
end

"""Choice probabilities for the basic model at new data."""
function predict_proba(p::BasicModeChoiceParameters, x::AbstractMatrix, avail::AbstractMatrix{Bool})
    V = x .* p.travel_time_coefficients' .+ p.mode_specific_constants'
    return softmax_rows(V, avail)[1]
end

"""Choice probabilities for the advanced model. `zone_o`/`zone_d` are zone positions (1..N)
indexing the columns of `zone_specific_mode_constants`."""
function predict_proba(p::AdvancedModeChoiceParameters, x::AbstractMatrix, avail::AbstractMatrix{Bool},
                       zone_o::AbstractVector{<:Integer}, zone_d::AbstractVector{<:Integer})
    E = p.zone_specific_mode_constants
    V = x .* p.travel_time_coefficients' .+ E[:, zone_o]' .+ E[:, zone_d]'
    return softmax_rows(V, avail)[1]
end

predict_proba(f::BasicModeChoiceFit, x, avail) = predict_proba(f.parameters, x, avail)
predict_proba(f::AdvancedModeChoiceFit, x, avail, zo, zd) = predict_proba(f.parameters, x, avail, zo, zd)

function _probs_at(s::ModelSpec, z)
    eta, gamma, zeta = unpack_parameters(s, z)
    return softmax_rows(utilities(s, eta, gamma, zeta, s.x, s.zone_o, s.zone_d), s.avail)[1]
end

# ============================================================
# OBJECTIVE, GRADIENT, HESSIAN (per person)
# ============================================================

"""NLL per person (plus optional ridge on zone offsets) and its analytic gradient."""
function nll_and_grad(s::ModelSpec, z::AbstractVector{<:Real})
    eta, gamma, zeta = unpack_parameters(s, z)
    V = utilities(s, eta, gamma, zeta, s.x, s.zone_o, s.zone_d)
    P, logp = softmax_rows(V, s.avail)
    nll = -sum(s.counts .* logp) / s.scale
    gradV = s.total .* P .- s.counts          # dNLL*scale / dV

    g_eta = [sum(view(gradV, :, k)) for k in s.eta_idx] ./ s.scale
    g_gam = [dot(view(gradV, :, k), view(s.x, :, k)) for k in s.gamma_idx] ./ s.scale
    parts = Vector{Float64}[g_eta, g_gam]

    if s.use_zones
        G = s.n_group
        gz = zeros(length(s.nonref) * G)
        for (i, k) in enumerate(s.nonref)
            acc = zeros(G)
            for r in eachindex(s.zone_o)
                v = gradV[r, k]
                acc[s.zone_o[r]] += v
                acc[s.zone_d[r]] += v
            end
            gz[(i-1)*G+1:i*G] = (acc .+ 2.0 * s.ridge .* view(zeta, k, :)) ./ s.scale
        end
        push!(parts, gz)
        nll += s.ridge * sum(abs2, view(zeta, s.nonref, :)) / s.scale
    end
    return nll, reduce(vcat, parts)
end

"""Exact Hessian of the NLL per person (same order as the packed parameters)."""
function full_hessian(s::ModelSpec, z::AbstractVector{<:Real})
    P = _probs_at(s, z)
    N, K = size(s.x)
    T = s.total

    cols = SparseMatrixCSC{Float64,Int}[]
    mode_of = Int[]
    for k in s.eta_idx
        push!(cols, sparse(ones(N, 1))); push!(mode_of, k)
    end
    for k in s.gamma_idx
        push!(cols, sparse(reshape(s.x[:, k], N, 1))); push!(mode_of, k)
    end
    if s.use_zones
        G = s.n_group
        Z = sparse([1:N; 1:N], [s.zone_o; s.zone_d], ones(2N), N, G)   # duplicates are summed
        for k in s.nonref
            push!(cols, Z); append!(mode_of, fill(k, G))
        end
    end
    D = reduce(hcat, cols)
    Np = size(D, 2)
    H = zeros(Np, Np)
    for a in 1:K
        ia = findall(==(a), mode_of)
        isempty(ia) && continue
        Da = D[:, ia]
        for b in 1:K
            ib = findall(==(b), mode_of)
            isempty(ib) && continue
            w = T .* (P[:, a] .* (a == b) .- P[:, a] .* P[:, b])
            H[ia, ib] = Matrix(Da' * Diagonal(w) * D[:, ib])
        end
    end
    H ./= s.scale
    n_head = length(s.eta_idx) + length(s.gamma_idx)
    if s.ridge > 0 && Np > n_head
        for i in n_head+1:Np
            H[i, i] += 2.0 * s.ridge / s.scale
        end
    end
    return H
end

"""Compare the analytic Hessian with finite differences of the analytic gradient.
Returns `max|H - H_fd| / max|H|`."""
function check_hessian(s::ModelSpec, z::AbstractVector{<:Real}; eps::Float64 = 1e-6)
    H = full_hessian(s, z)
    Hn = zeros(size(H))
    for i in eachindex(z)
        dz = zeros(length(z)); dz[i] = eps
        Hn[:, i] = (nll_and_grad(s, z .+ dz)[2] .- nll_and_grad(s, z .- dz)[2]) ./ (2eps)
    end
    Hn = (Hn + Hn') / 2
    rel = maximum(abs, H .- Hn) / max(maximum(abs, H), 1e-300)
    @info "Hessian check (finite differences)" n_parameters = length(z) rel_error = rel ok = rel < 1e-5
    return rel
end

# ============================================================
# OPTIMIZATION HELPERS
# ============================================================

"""Gradient with components pointing out of the feasible region at active bounds set to 0."""
function projected_grad(z, g, lo, hi; bound_tol=1e-9)
    gp = copy(g)
    for i in eachindex(z)
        abs(z[i] - lo[i]) < bound_tol && g[i] > 0 && (gp[i] = 0.0)
        abs(z[i] - hi[i]) < bound_tol && g[i] < 0 && (gp[i] = 0.0)
    end
    return gp
end

free_mask(z, g, lo, hi; bound_tol=1e-9) =
    .!(((abs.(z .- lo) .< bound_tol) .& (g .> 0)) .| ((abs.(z .- hi) .< bound_tol) .& (g .< 0)))

function optim_stop_reason(res)
    Optim.iteration_limit_reached(res) && return "maxiter"
    Optim.g_converged(res) && return "gtol"
    Optim.f_converged(res) && return "ftol"
    Optim.x_converged(res) && return "xtol"
    return "other"
end

"""Result of the optimization before the statistical post-processing."""
struct RawEstimate
    z::Vector{Float64}
    z_lbfgs::Vector{Float64}
    converged::Bool
    result::Any
    restarts::Vector{RestartRecord}
    polish::Vector{PolishRecord}
    step_ratio::Float64
    decrement_lbfgs::Tuple{Float64,Float64}
    decrement_polish::Tuple{Float64,Float64}
end

function run_lbfgs(s::ModelSpec, z0, lo, hi)
    st = s.settings
    f(z) = nll_and_grad(s, z)[1]
    g!(G, z) = (G .= nll_and_grad(s, z)[2]; G)
    function fg!(G, z)
        nll, g = nll_and_grad(s, z)
        G === nothing || (G .= g)
        return nll
    end
    opts = Optim.Options(iterations = st.maxiter, g_abstol = st.gtol, f_reltol = st.ftol,
                         outer_g_abstol = st.gtol, outer_f_reltol = st.ftol)
    z = copy(z0)
    restarts = RestartRecord[]
    converged = false
    res = nothing
    nll_prev = nll_and_grad(s, z)[1]
    for rnd in 1:st.max_restart_rounds
        od = OnceDifferentiable(f, g!, fg!, z)
        res = Optim.optimize(od, lo, hi, z, Fminbox(LBFGS(m = st.maxcor)), opts)
        z = copy(Optim.minimizer(res))
        nll, g = nll_and_grad(s, z)
        gmax = maximum(abs, projected_grad(z, g, lo, hi))
        last_step = rnd == 1 ? NaN : (nll_prev - nll) / max(abs(nll_prev), abs(nll), 1.0)
        nll_prev = nll
        push!(restarts, RestartRecord(rnd, Optim.iterations(res), optim_stop_reason(res),
                                      nll, last_step, gmax))
        step_ok = rnd == 1 ? st.max_restart_rounds == 1 : abs(last_step) <= st.accept_ftol
        converged = gmax <= st.accept_gtol && step_ok
        converged && break
    end
    return z, restarts, converged, res
end

"""Newton steps on the free parameters; a step is only accepted if the NLL does not increase."""
function newton_polish(s::ModelSpec, z0, lo, hi)
    z = copy(z0)
    hist = PolishRecord[]
    for it in 0:s.settings.polish_iterations-1
        nll, g = nll_and_grad(s, z)
        gp = projected_grad(z, g, lo, hi)
        gmax = maximum(abs, gp)
        push!(hist, PolishRecord(it, gmax, nll))
        gmax < 1e-12 && break
        H = full_hessian(s, z)
        free = free_mask(z, g, lo, hi)
        d = zeros(length(z))
        d[free] = -(pinv(Matrix(Symmetric(H[free, free])); rtol = 1e-12) * gp[free])
        t = 1.0; accepted = false; zt = z
        for _ in 1:30
            zt = clamp.(z .+ t .* d, lo, hi)
            if nll_and_grad(s, zt)[1] <= nll
                accepted = true
                break
            end
            t /= 2
        end
        if !accepted
            @warn "Newton polish: no further NLL improvement, stopping"
            break
        end
        z = zt
    end
    _, g_end = nll_and_grad(s, z)
    gmax_end = maximum(abs, projected_grad(z, g_end, lo, hi))
    return z, hist, gmax_end <= s.settings.accept_gtol
end

"""Newton step in standard errors: max |dtheta_i| / SE_i."""
function newton_step_ratio(s::ModelSpec, z, lo, hi)
    H = full_hessian(s, z)
    _, g = nll_and_grad(s, z)
    free = free_mask(z, g, lo, hi)
    Hf = Matrix(Symmetric(H[free, free]))
    dtheta = -(pinv(Hf; rtol = 1e-12) * g[free])
    se = sqrt.(max.(diag(pinv(Hf; rtol = 1e-10) ./ s.scale), 1e-300))
    return maximum(abs.(dtheta) ./ se)
end

"""Remaining gain of a full Newton step: (per person, total LL units)."""
function newton_decrement(s::ModelSpec, z, lo, hi)
    H = full_hessian(s, z)
    _, g = nll_and_grad(s, z)
    free = free_mask(z, g, lo, hi)
    Hf = Matrix(Symmetric(H[free, free])); gf = g[free]
    dec = 0.5 * dot(gf, pinv(Hf; rtol = 1e-12) * gf)
    return dec, dec * s.scale
end

"""Full estimation: L-BFGS rounds, Newton polish, convergence check, decrements."""
function estimate(s::ModelSpec; verify_hessian::Bool = false)
    lo, hi = parameter_bounds(s)
    z, restarts, conv, res = run_lbfgs(s, pack_start(s), lo, hi)
    Optim.converged(res) || @warn "Optimizer did not report convergence" stop = restarts[end].stop
    z_l = copy(z)
    polish = PolishRecord[]
    if s.settings.polish_iterations > 0
        z, polish, conv = newton_polish(s, z, lo, hi)
    end
    ratio = newton_step_ratio(s, z, lo, hi)
    s.settings.polish_iterations > 0 && (conv = conv && ratio <= 0.1)
    verify_hessian && check_hessian(s, z)
    return RawEstimate(z, z_l, conv, res, restarts, polish, ratio,
                       newton_decrement(s, z_l, lo, hi), newton_decrement(s, z, lo, hi))
end

# ============================================================
# METRICS
# ============================================================

"""Observed per-OD shares (0 for unavailable modes and OD pairs without demand)."""
function observed_shares(counts, avail)
    T = vec(sum(counts; dims = 2))
    return ifelse.(avail .& (T .> 0), counts ./ max.(T, 1e-300), 0.0)
end

loglik(P, counts, avail) = sum(ifelse.(avail, counts .* log.(clamp.(P, 1e-300, 1.0)), 0.0))

"""Log-likelihood of the null model: equal shares across available modes."""
loglik_equal_shares(counts, avail) =
    -sum(vec(sum(counts; dims = 2)) .* log.(max.(vec(sum(avail; dims = 2)), 1)))

function market_shares(P, counts)
    total = sum(counts)
    total <= 0 && return zeros(size(counts, 2)), zeros(size(counts, 2)), 0.0
    obs = vec(sum(counts; dims = 1)) ./ total
    pred = vec(sum(P .* vec(sum(counts; dims = 2)); dims = 1)) ./ total
    return obs, pred, total
end

function evaluate_metrics(P, counts, avail, n_params::Int)
    ll = loglik(P, counts, avail)
    total = vec(sum(counts; dims = 2))
    total_demand = sum(counts)
    obs = observed_shares(counts, avail)
    w = total ./ max(sum(total), 1e-300)
    diff2 = ifelse.(avail, (obs .- P) .^ 2, 0.0)
    n_av = max.(vec(sum(avail; dims = 2)), 1)
    rmse = sqrt(sum(w .* (vec(sum(diff2; dims = 2)) ./ n_av)))
    mae = sum(ifelse.(avail, abs.(obs .- P), 0.0)) / sum(avail)
    mo, mp, _ = market_shares(P, counts)
    return ModelMetrics(ll, -ll, -ll / max(total_demand, 1e-300), rmse, mae,
                        n_params * log(max(total_demand, 1.0)) - 2ll,
                        size(counts, 1), total_demand, mo, mp)
end

"""Pearson dispersion, total and per mode."""
function dispersion_phi(P, counts, avail, n_params::Int)
    T = vec(sum(counts; dims = 2))
    v = T .* P .* (1 .- P)
    m = avail .& (v .> 1e-12)
    pear = ifelse.(m, (counts .- T .* P) ./ sqrt.(max.(v, 1e-300)), 0.0)
    n_cells = sum(m)
    df = max(n_cells - n_params, 1)
    per_mode = [any(m[:, k]) ? mean(abs2, pear[m[:, k], k]) : NaN for k in axes(P, 2)]
    return DispersionResult(sum(abs2, pear) / df, per_mode, df, n_cells)
end

# ============================================================
# POST-PROCESSING SHARED BY BOTH MODELS
# ============================================================

function _finalize(s::ModelSpec, raw::RawEstimate, compute_vcov::Bool)
    z = raw.z
    lo, hi = parameter_bounds(s)
    Pn = n_parameters(s)
    _, g = nll_and_grad(s, z)
    gp = projected_grad(z, g, lo, hi)

    H = full_hessian(s, z); H = (H + H') / 2
    eig = eigvals(Symmetric(H))
    max_abs = max(maximum(abs, eig), 1e-300)
    pos = eig .> 1e-10 * max_abs
    cond_all = any(pos) ? maximum(eig[pos]) / minimum(eig[pos]) : Inf

    cov = pinv(H; rtol = 1e-10) ./ s.scale
    dv = diag(cov)
    se = sqrt.(max.(dv, 0.0))
    dd = sqrt.(max.(dv, 1e-300))
    corr = cov ./ (dd * dd')
    corr[.!isfinite.(corr)] .= 0.0
    for i in 1:Pn
        corr[i, i] = 1.0
    end

    t = ifelse.(se .> 0, z ./ se, NaN)
    pv = [isfinite(ti) ? 2 * ccdf(Normal(), abs(ti)) : NaN for ti in t]
    at_bound = (abs.(z .- lo) .< s.bound_tol) .| (abs.(z .- hi) .< s.bound_tol)
    inference = ParameterInference(parameter_names(s), copy(z), se, t, pv, lo, hi, at_bound)

    # curvature on free parameters (not at a bound)
    free = .!at_bound
    if any(free)
        eigf = eigvals(Symmetric(H[free, free]))
        posf = eigf .> 1e-12 * maximum(eigf)
        lam_min = any(posf) ? minimum(eigf[posf]) : NaN
        cond_free = any(posf) ? maximum(eigf[posf]) / lam_min : Inf
    else
        lam_min = NaN; cond_free = NaN
    end
    gtol_derived = 0.1 * sqrt(lam_min / s.scale)
    curvature = CurvatureSummary(eig, cond_all, count(free), lam_min, cond_free, gtol_derived,
                                 compute_vcov ? corr : zeros(0, 0))

    i_max = argmax(abs.(gp))
    optimization = OptimizationSummary(
        raw.restarts, raw.polish, raw.restarts[end].stop, length(raw.restarts),
        raw.restarts[end].gmax, maximum(abs, gp), norm(g), norm(gp) / sqrt(Pn), i_max,
        at_bound[i_max], count(abs.(gp .- g) .> 0), raw.step_ratio,
        raw.decrement_lbfgs, raw.decrement_polish)

    # metrics and goodness of fit
    P = _probs_at(s, z)
    metrics = evaluate_metrics(P, s.counts, s.avail, Pn)
    ll_hat = metrics.loglikelihood
    ll0 = loglik_equal_shares(s.counts, s.avail)

    K = size(s.x, 2)
    cspec = ModelSpec(s.x, s.counts, s.avail, falses(K); reference_mode = s.reference_mode,
                      settings = s.settings, mode_names = s.mode_names)
    craw = estimate(cspec)
    ll_c = loglik(_probs_at(cspec, craw.z), s.counts, s.avail)
    df_lr = Pn - n_parameters(cspec)
    lr = 2 * (ll_hat - ll_c)
    lr_p = df_lr > 0 ? ccdf(Chisq(df_lr), lr) : NaN
    td = metrics.total_demand
    goodness = GoodnessOfFit(ll0, ll_c, 1 - ll_hat / ll0, ll_c != 0 ? 1 - ll_hat / ll_c : NaN,
                             lr, df_lr, lr_p, exp(ll_hat / td), exp(ll0 / td), exp(ll_c / td),
                             dispersion_phi(P, s.counts, s.avail, Pn))

    # --- convert gamma entries from the internal scale to per-second values ---
    D = s.settings.time_divisor
    conv = ones(Pn)
    n_eta = length(s.eta_idx); n_gam = length(s.gamma_idx)
    conv[n_eta+1:n_eta+n_gam] .= 1 / D

    inference = ParameterInference(
        inference.names,
        inference.estimates .* conv,
        inference.se .* conv,
        inference.t_values,            # scale-invariant
        inference.p_values,            # scale-invariant
        inference.lower .* conv,       # -Inf * positive factor stays -Inf
        inference.upper .* conv,
        inference.at_bound)            # was determined on the internal scale

    se_s  = se .* conv
    cov_s = cov .* (conv * conv')

    return (; inference, optimization, curvature, metrics, goodness, se = se_s,
            vcov = compute_vcov ? cov_s : zeros(0, 0), n_parameters = Pn)

end

# ============================================================
# FIT FUNCTIONS
# ============================================================

"""
Fit the basic model V_k = eta_k + gamma_k * x_k (reference mode: eta = 0).
`gamma` is only estimated for modes whose travel time varies enough (structural diagnosis).
"""
function fit_basic_model(data::PreparedData;
                         settings::OptimizerSettings = OptimizerSettings(),
                         reference_mode::Int = 4,
                         mode_names = ["pedestrian", "bike", "car"],
                         verify_hessian::Bool = false)
    D = settings.time_divisor
    D > 0 || error("`time_divisor` must be positive.")
    structural, free_gamma = structural_diagnosis(data.times, data.avail; mode_names)  # seconds
    s = ModelSpec(data.times ./ D, data.counts, data.avail, free_gamma;
                  reference_mode, settings, mode_names)
    raw = estimate(s; verify_hessian)
    f = _finalize(s, raw, true)

    K = size(data.times, 2)
    eta, gamma_int, _ = unpack_parameters(s, raw.z)
    gamma = gamma_int ./ D                                      # per second
    n_eta = length(s.eta_idx); n_gam = length(s.gamma_idx)
    se_eta = fill(NaN, K);   se_eta[s.eta_idx] = f.se[1:n_eta]
    se_gamma = fill(NaN, K); se_gamma[s.gamma_idx] = f.se[n_eta+1:n_eta+n_gam]  # per second

    return BasicModeChoiceFit(
        BasicModeChoiceParameters(eta, gamma), se_eta, se_gamma, f.vcov,
        f.metrics.loglikelihood, f.metrics.total_demand, f.metrics.n_od, f.n_parameters,
        reference_mode, raw.converged, raw.result,
        collect(String, mode_names), s.scale, structural, f.inference, f.optimization,
        f.curvature, f.metrics, f.goodness)
end

function fit_basic_model(fit_configuration_file::AbstractString)
    configuration = load_fit_configuration(fit_configuration_file)

    raw_data = load_raw_sheets(
        datadir(configuration.travel_time_file...), datadir(configuration.demand_file...), datadir(configuration.distances_file...),
        mode_names = configuration.mode_names,
        scan_max = configuration.number_of_demand_zones
        )
    n, zone_ids = detect_zone_block(raw_data, mode_names = configuration.mode_names, scan_max = configuration.number_of_demand_zones)
    travel_times, demand, distances = load_all_data(raw_data, n; mode_names=configuration.mode_names)
    data = prepare_data(travel_times, demand, distances)

    od_demand = vec(sum(data.counts; dims = 2))
    edges = make_distance_bins(data.dist_ref; weights = od_demand)
    edges = merge_small_classes(edges, data.dist_ref, od_demand)

    fit_results = fit_basic_model(data,
                                  settings = configuration.optimizer_settings,
                                  reference_mode = configuration.reference_mode,
                                  mode_names = configuration.mode_names,
                                  verify_hessian = configuration.verify_hessian,
                                  )
    
    if configuration.compute_analysis_report
        analysis = analyze_variant("$(configuration.save)_absolute", fit_results, data, edges)
        save_variant_report(analysis; out_dir = datadir(configuration.report_dir...), zone_ids = zone_ids, compute_vcov = configuration.compute_vcov)
    end
    save_time_table(fit_results, "absolute"; out_dir = datadir(configuration.output_dir...))
    save_offset_table(fit_results, "absolute"; out_dir = datadir(configuration.output_dir...), zone_ids = zone_ids)

    return fit_results
end

"""
Fit the advanced model V_k = zeta_k[g(o)] + zeta_k[g(d)] + gamma_k * x_k.
`grouping` defines the parameter groups (see `build_zone_grouping`); the result is
expanded to all zones. `ridge` is an L2 penalty on the zone offsets.
"""
function fit_advanced_model(data::PreparedData, grouping::ZoneGrouping, zone_ids::AbstractVector{<:Integer};
                            ridge::Float64 = 0.0,
                            settings::OptimizerSettings = OptimizerSettings(),
                            reference_mode::Int = 4,
                            mode_names = ["pedestrian", "bike", "car"],
                            compute_vcov::Bool = true,
                            verify_hessian::Bool = false)
    length(grouping.zone_to_group) == data.n_zones ||
        error("Zone grouping does not match the number of zones in the data.")
    D = settings.time_divisor
    D > 0 || error("`time_divisor` must be positive.")
    structural, free_gamma = structural_diagnosis(data.times, data.avail; mode_names)
    s = ModelSpec(data.times ./ D, data.counts, data.avail, free_gamma;
                  zone_o = grouping.zone_to_group[data.origin_idx],
                  zone_d = grouping.zone_to_group[data.dest_idx],
                  n_group = grouping.n_groups, ridge, reference_mode, settings, mode_names)
    raw = estimate(s; verify_hessian)
    f = _finalize(s, raw, compute_vcov)

    K = size(data.times, 2); N = data.n_zones; G = grouping.n_groups
    _, gamma_int, zeta = unpack_parameters(s, raw.z)
    gamma = gamma_int ./ D                                      # per second
    E = zeros(K, N)
    for n in 1:N
        E[:, n] = zeta[:, grouping.zone_to_group[n]]
    end
    n_gam = length(s.gamma_idx)
    se_gamma = fill(NaN, K); se_gamma[s.gamma_idx] = f.se[1:n_gam]   # per second
    SE = fill(NaN, K, N)
    for (i, k) in enumerate(s.nonref)
        seg = f.se[n_gam+(i-1)*G+1 : n_gam+i*G]
        SE[k, :] = seg[grouping.zone_to_group]
    end

    return AdvancedModeChoiceFit(
        AdvancedModeChoiceParameters(E, gamma, Dict((zone, idx) for (idx, zone) in enumerate(zone_ids))), 
        SE, se_gamma, 
        f.vcov, f.metrics.loglikelihood, f.metrics.total_demand, f.metrics.n_od, f.n_parameters,
        reference_mode, Float64(ridge), raw.converged, raw.result,
        collect(String, mode_names), s.scale, grouping, structural, f.inference,
        f.optimization, f.curvature, f.metrics, f.goodness)
end

function fit_advanced_model(fit_configuration_file::AbstractString)
    configuration = load_fit_configuration(fit_configuration_file)

    raw_data = load_raw_sheets(
        datadir(configuration.travel_time_file...), datadir(configuration.demand_file...), datadir(configuration.distances_file...),
        mode_names = configuration.mode_names,
        scan_max = configuration.number_of_demand_zones
        )
    n, zone_ids = detect_zone_block(raw_data, mode_names = configuration.mode_names, scan_max = configuration.number_of_demand_zones)
    travel_times, demand, distances = load_all_data(raw_data, n; mode_names=configuration.mode_names)
    data = prepare_data(travel_times, demand, distances)

    od_demand = vec(sum(data.counts; dims = 2))
    edges = make_distance_bins(data.dist_ref; weights = od_demand)
    edges = merge_small_classes(edges, data.dist_ref, od_demand)

    grouping = build_zone_grouping(data.origin_idx, data.dest_idx, od_demand, data.n_zones)

    fit_results = fit_advanced_model(data, grouping, zone_ids,
                                     ridge = configuration.ridge,
                                     settings = configuration.optimizer_settings,
                                     reference_mode = configuration.reference_mode,
                                     mode_names = configuration.mode_names,
                                     compute_vcov = configuration.compute_vcov,
                                     verify_hessian = configuration.verify_hessian,
                                     )
    
    if configuration.compute_analysis_report
        analysis = analyze_variant("$(configuration.save)_absolute_zones_sym", fit_results, data, edges)
        save_variant_report(analysis, out_dir = datadir(configuration.report_dir...), zone_ids = zone_ids, compute_vcov = configuration.compute_vcov)
    end
    save_time_table(fit_results, "absolute_zones_sym"; out_dir = datadir(configuration.output_dir...))
    save_offset_table(fit_results, "absolute_zones_sym"; out_dir = datadir(configuration.output_dir...), zone_ids = zone_ids)

    return fit_results
end

# ============================================================
# Modal Share Prediction
# ============================================================

"""
    predict_mode_shares(params, od_traveltime) -> Array{Float64,3}

Predicted choice probabilities for every OD pair, returned in the same
`N x N x K` layout as the inputs. Unavailable modes receive a probability of
zero; pairs with fewer than one available modes yield `NaN`.
"""
function predict_mode_shares(params::BasicModeChoiceParameters,
                             od_traveltime::AbstractArray{<:Real,3})
    N, _, K = size(od_traveltime)
    out = fill(NaN, N, N, K)
    V = Vector{Float64}(undef, K)
    p = Vector{Float64}(undef, K)
    av = Vector{Bool}(undef, K)

    @inbounds for d in 1:N, o in 1:N
        navail = 0
        for k in 1:K
            t = Float64(od_traveltime[o, d, k])
            ok = isfinite(t) && t > 0
            av[k] = ok
            navail += ok
            V[k] = ok ? params.mode_specific_constants[k] +
                        params.travel_time_coefficients[k] * t : 0.0
        end
        navail >= 1 || continue
        softmax_column!(p, V, av, K)
        for k in 1:K
            out[o, d, k] = p[k]
        end
    end
    return out
end

function predict_mode_shares(params::AdvancedModeChoiceParameters,
                             od_traveltime::AbstractArray{<:Real,3})
    N, _, K = size(od_traveltime)
    size(params.zone_specific_mode_constants, 2) == N ||
        throw(DimensionMismatch("zone constants do not match the number of zones"))
    E = params.zone_specific_mode_constants
    out = fill(NaN, N, N, K)
    V = Vector{Float64}(undef, K)
    p = Vector{Float64}(undef, K)
    av = Vector{Bool}(undef, K)

    @inbounds for d in 1:N, o in 1:N
        navail = 0
        for k in 1:K
            t = Float64(od_traveltime[o, d, k])
            ok = isfinite(t) && t >= 0
            av[k] = ok
            navail += ok
            V[k] = ok ? E[k, o] + E[k, d] +
                        params.travel_time_coefficients[k] * t : 0.0
        end
        navail >= 1 || continue
        softmax_column!(p, V, av, K)
        for k in 1:K
            out[o, d, k] = p[k]
        end
    end
    return out
end

"""
    softmax_column!(p, V, avail, K) -> logZ

Stable softmax over the available modes, writing probabilities into `p` and
returning the log normaliser. Unavailable entries of `p` are set to zero.
"""
@inline function softmax_column!(p::AbstractVector{Float64},
                                 V::AbstractVector{Float64},
                                 avail::AbstractVector{Bool}, K::Int)
    vmax = -Inf
    @inbounds for k in 1:K
        if avail[k] && V[k] > vmax
            vmax = V[k]
        end
    end
    s = 0.0
    @inbounds for k in 1:K
        if avail[k]
            e = exp(V[k] - vmax)
            p[k] = e
            s += e
        else
            p[k] = 0.0
        end
    end
    inv_s = 1.0 / s
    @inbounds for k in 1:K
        p[k] *= inv_s
    end
    return vmax + log(s)
end

# ============================================================
# DISTANCE CLASSES
# ============================================================

"""Summary of the distance distribution."""
function describe_distances(dist_ref)
    q = quantile(dist_ref, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    return (min = q[1], p1 = q[2], p5 = q[3], q1 = q[4], median = q[5], q3 = q[6],
            p95 = q[7], p99 = q[8], max = q[9], mean = mean(dist_ref), range = q[9] - q[1])
end

function _nice_round(v)
    v <= 0 && return 0.0
    base = 10.0^floor(log10(v))
    frac = v / base
    for cut in (1.0, 2.0, 2.5, 5.0, 10.0)
        frac <= cut && return cut * base
    end
    return 10.0 * base
end

function _interp(x, xp, fp)
    x <= xp[1] && return fp[1]
    x >= xp[end] && return fp[end]
    i = searchsortedlast(xp, x)
    xp[i+1] == xp[i] && return fp[i+1]
    return fp[i] + (fp[i+1] - fp[i]) * (x - xp[i]) / (xp[i+1] - xp[i])
end

"""
Class edges from the observed distances. `method`: `:quantile` (equal demand per class when
`weights` are given), `:round` (rounded quantiles) or `:log` (log-equidistant).
"""
function make_distance_bins(dist_ref::AbstractVector; weights = nothing,
                            n_classes::Int = 8, method::Symbol = :quantile)
    d_min, d_max = minimum(dist_ref), maximum(dist_ref)
    if method == :log
        edges = exp.(range(log(max(d_min, 1.0)), log(d_max); length = n_classes + 1))
    else
        probs = range(0, 1; length = n_classes + 1)
        if weights === nothing
            edges = quantile(dist_ref, probs)
        else
            order = sortperm(dist_ref)
            ds = dist_ref[order]; cum = cumsum(weights[order]) ./ sum(weights)
            edges = [_interp(p, cum, ds) for p in probs]
        end
        if method == :round
            inner = sort(unique(_nice_round.(edges[2:end-1])))
            edges = [d_min; inner; d_max]
        end
    end
    edges = unique(sort(Float64.(edges)))
    edges[1] = min(edges[1], d_min)
    edges[end] = max(edges[end], d_max) + 1.0
    return edges
end

"""Class index (1-based) of each distance."""
class_index(d, edges) = clamp(searchsortedlast(@view(edges[2:end-1]), d) + 1, 1, length(edges) - 1)

"""Merge classes with too little demand or too few OD pairs into their neighbor."""
function merge_small_classes(edges::Vector{Float64}, dist_ref, weights;
                             min_share::Float64 = 0.02, min_od::Int = 500)
    edges = copy(edges)
    changed = true
    while changed && length(edges) > 3
        changed = false
        idx = [class_index(d, edges) for d in dist_ref]
        total = sum(weights)
        for c in 1:length(edges)-1
            m = idx .== c
            if sum(weights[m]) / total < min_share || count(m) < min_od
                deleteat!(edges, c == length(edges) - 1 ? c : c + 1)
                changed = true
                break
            end
        end
    end
    return edges
end

function bin_labels_from_edges(edges)
    labels = String[]
    for i in 1:length(edges)-1
        lo, hi = edges[i] / 1000, edges[i+1] / 1000
        if i == length(edges) - 1
            push!(labels, lo >= 1 ? ">" * string(round(lo; digits = 1)) :
                                    ">" * string(round(Int, lo * 1000)) * "m")
        elseif hi < 1.0
            push!(labels, string(round(Int, lo * 1000)) * "-" * string(round(Int, hi * 1000)) * "m")
        else
            push!(labels, string(round(lo; digits = 1)) * "-" * string(round(hi; digits = 1)))
        end
    end
    return labels
end

# ============================================================
# DIAGNOSTIC RESULT STRUCTS
# ============================================================

"""Fit quality within one distance class."""
struct DistanceClassResult
    label::String
    d_lo::Float64
    d_hi::Float64
    d_mid::Float64
    n_od::Int
    demand::Float64
    demand_share::Float64
    nll_per_person::Float64
    p_geom::Float64
    p_geom_null::Float64
    lift::Float64
    rho2::Float64
    rmse::Float64
    mae::Float64
    obs_share::Vector{Float64}
    pred_share::Vector{Float64}
    max_abs_dev::Float64
end

"""Bias/variance decomposition of the weighted MSE (overall or for one class)."""
struct BiasVarianceResult
    label::String
    n_od::Int
    demand::Float64
    bias::Vector{Float64}
    var_k::Vector{Float64}
    mse_k::Vector{Float64}
    rmse_k::Vector{Float64}
    mse_total::Float64
    bias2_total::Float64
    var_total::Float64
    rmse_total::Float64
    bias_share::Float64
end

struct BiasVariance
    overall::BiasVarianceResult
    by_class::Vector{BiasVarianceResult}
end

"""Residuals per OD pair and mode (`NaN` for unavailable modes)."""
struct ODResiduals
    origin::Vector{Int}
    dest::Vector{Int}
    dist::Vector{Float64}
    demand::Vector{Float64}
    obs::Matrix{Float64}
    pred::Matrix{Float64}
    avail::Matrix{Bool}
    abs_res::Matrix{Float64}     # observed - predicted share
    wgt_res::Matrix{Float64}     # (observed - predicted) * demand
    rmse_od::Vector{Float64}
    tvd::Vector{Float64}
    impact::Vector{Float64}      # tvd * demand
end

"""Complete analysis of one model variant."""
struct VariantAnalysis
    variant::String
    fit::Union{BasicModeChoiceFit,AdvancedModeChoiceFit}
    distance_edges::Vector{Float64}
    distance_labels::Vector{String}
    distance::Vector{DistanceClassResult}
    bias_variance::BiasVariance
    od_residuals::ODResiduals
    pair_corr::Dict{String,Float64}      # corr(eta_k, gamma_k), basic model only
end

# ============================================================
# DISTANCE-CLASS DIAGNOSTICS
# ============================================================

"""Fit quality per distance class (classes without demand are skipped)."""
function evaluate_by_distance(P, counts, avail, dist_ref, edges, labels)
    cls = [class_index(d, edges) for d in dist_ref]
    tot_all = sum(counts)
    rows = DistanceClassResult[]
    for (c, label) in enumerate(labels)
        m = findall(==(c), cls)
        isempty(m) && continue
        cm, pm, am = counts[m, :], P[m, :], avail[m, :]
        tot = sum(cm)
        tot <= 0 && continue

        t_od = vec(sum(cm; dims = 2))
        obs = vec(sum(cm; dims = 1)) ./ tot
        pred = vec(sum(pm .* t_od; dims = 1)) ./ tot

        ll = loglik(pm, cm, am)
        nll_pp = -ll / tot
        ll0 = loglik_equal_shares(cm, am)
        rho2 = ll0 != 0 ? 1 - ll / ll0 : NaN
        p_geom = exp(-nll_pp)
        p_null = exp(ll0 / tot)

        obs_od = ifelse.(am, cm ./ max.(t_od, 1e-300), 0.0)
        w = t_od ./ sum(t_od)
        diff2 = ifelse.(am, (obs_od .- pm) .^ 2, 0.0)
        n_av = max.(vec(sum(am; dims = 2)), 1)
        rmse = sqrt(sum(w .* (vec(sum(diff2; dims = 2)) ./ n_av)))
        mae = sum(ifelse.(am, abs.(obs_od .- pm), 0.0)) / sum(am)

        push!(rows, DistanceClassResult(
            label, edges[c], edges[c+1], 0.5 * (edges[c] + edges[c+1]),
            length(m), tot, tot / tot_all, nll_pp, p_geom, p_null, p_geom / p_null,
            rho2, rmse, mae, obs, pred, maximum(abs, pred .- obs)))
    end
    return rows
end

# ============================================================
# BIAS-VARIANCE DECOMPOSITION
# ============================================================

"""
Decompose the demand-weighted MSE into squared bias and variance,
overall and per distance class.
Bias per mode = demand-weighted mean of the residuals (observed - model).
"""
function bias_variance_decomposition(P, counts, avail, dist_ref, edges, labels)
    total = vec(sum(counts; dims = 2))
    obs = ifelse.(avail, counts ./ max.(total, 1e-300), 0.0)
    resid = ifelse.(avail, obs .- P, 0.0)

    function decompose(idx::Vector{Int}, label::String)
        cm, rm, am = counts[idx, :], resid[idx, :], avail[idx, :]
        t = vec(sum(cm; dims = 2))
        sum(t) <= 0 && return nothing
        w = t ./ sum(t)

        bias_k = vec(sum(w .* rm; dims = 1))
        var_k = vec(sum(w .* (rm .- bias_k') .^ 2; dims = 1))
        mse_k = bias_k .^ 2 .+ var_k

        n_av = max.(vec(sum(am; dims = 2)), 1)
        mse_tot = sum(w .* vec(sum(rm .^ 2; dims = 2)) ./ n_av)
        active = vec(any(am; dims = 1))
        bias2 = sum(abs2, bias_k[active]) / max(count(active), 1)
        var_tot = max(mse_tot - bias2, 0.0)

        return BiasVarianceResult(label, length(idx), sum(t), bias_k, var_k, mse_k,
                                  sqrt.(mse_k), mse_tot, bias2, var_tot, sqrt(mse_tot),
                                  mse_tot > 0 ? bias2 / mse_tot : 0.0)
    end

    overall = decompose(collect(1:size(counts, 1)), "overall")
    overall === nothing && error("No demand available for the bias-variance decomposition.")

    cls = [class_index(d, edges) for d in dist_ref]
    by_class = BiasVarianceResult[]
    for (c, label) in enumerate(labels)
        d = decompose(findall(==(c), cls), label)
        d === nothing || push!(by_class, d)
    end
    return BiasVariance(overall, by_class)
end

# ============================================================
# OD RESIDUALS
# ============================================================

"""Residuals per OD pair and mode: absolute (share points) and
demand-weighted (persons). `NaN` for unavailable modes."""
function compute_od_residuals(P, counts, avail, dist_ref, origin_idx, dest_idx)
    total = vec(sum(counts; dims = 2))
    obs = ifelse.(avail, counts ./ max.(total, 1e-300), 0.0)
    abs_res = ifelse.(avail, obs .- P, NaN)
    wgt_res = ifelse.(avail, (obs .- P) .* total, NaN)

    n_av = max.(vec(sum(avail; dims = 2)), 1)
    r0 = ifelse.(avail, obs .- P, 0.0)
    rmse_od = sqrt.(vec(sum(r0 .^ 2; dims = 2)) ./ n_av)
    tvd = 0.5 .* vec(sum(abs.(r0); dims = 2))

    return ODResiduals(copy(origin_idx), copy(dest_idx), copy(dist_ref), total,
                       obs, copy(P), copy(avail), abs_res, wgt_res,
                       rmse_od, tvd, tvd .* total)
end

# ============================================================
# ANALYSIS OF ONE VARIANT
# ============================================================

_predict(f::BasicModeChoiceFit, d::PreparedData) =
    predict_proba(f.parameters, d.times, d.avail)
_predict(f::AdvancedModeChoiceFit, d::PreparedData) =
    predict_proba(f.parameters, d.times, d.avail, d.origin_idx, d.dest_idx)

"""
Run all diagnostics for a fitted model: distance classes, bias-variance
decomposition, OD residuals and the eta/gamma correlation per mode.
`edges` are the distance class edges (see `make_distance_bins` and `merge_small_classes`).
"""
function analyze_variant(variant::AbstractString,
                         fit::Union{BasicModeChoiceFit,AdvancedModeChoiceFit},
                         data::PreparedData, edges::Vector{Float64})
    labels = bin_labels_from_edges(edges)
    P = _predict(fit, data)

    dist_rows = evaluate_by_distance(P, data.counts, data.avail, data.dist_ref, edges, labels)
    bv = bias_variance_decomposition(P, data.counts, data.avail, data.dist_ref, edges, labels)
    res = compute_od_residuals(P, data.counts, data.avail, data.dist_ref,
                               data.origin_idx, data.dest_idx)

    pair_corr = Dict{String,Float64}()
    C = fit.curvature.correlation
    names = fit.inference.names
    if size(C, 1) == length(names)
        for mode in fit.mode_names
            i = findfirst(==("eta_$mode"), names)
            j = findfirst(==("gamma_$mode"), names)
            (i === nothing || j === nothing) || (pair_corr[mode] = C[i, j])
        end
    end

    return VariantAnalysis(String(variant), fit, edges, labels, dist_rows, bv, res, pair_corr)
end

# ============================================================
# CSV EXPORT
# ============================================================

"""Format a number as a string with decimal comma. Empty for `nothing`/NaN/Inf."""
function _fl(v, nd::Int = 6)
    f = try
        Float64(v)
    catch
        return ""
    end
    isfinite(f) || return ""
    s = if f != 0 && abs(f) < 10.0^(-nd)
        @sprintf("%.6e", f)
    else
        Printf.format(Printf.Format("%.$(nd)f"), f)
    end
    return replace(s, "." => ",")
end

"""Format a p-value; very small values are shown as `<0,000001` instead of 0."""
function _fp(p)
    isfinite(p) || return ""
    return p < 1e-6 ? "<0,000001" : _fl(p, 6)
end

"""Significance stars for a p-value."""
function _stars(p)
    isfinite(p) || return ""
    return p < 0.001 ? "***" : p < 0.01 ? "**" : p < 0.05 ? "*" : ""
end

# Convert a cell to its CSV text (floats get 8 decimals, everything else is kept)
_cell(v::AbstractFloat) = _fl(v, 8)
_cell(v) = string(v)

# Quote a field if it contains the delimiter, a quote or a line break
function _csv_field(s::AbstractString)
    if occursin(';', s) || occursin('"', s) || occursin('\n', s)
        return "\"" * replace(s, "\"" => "\"\"") * "\""
    end
    return s
end

"""Write a CSV file (delimiter `;`, UTF-8 with BOM). Returns the path."""
function _write_csv(path::AbstractString, header, rows)
    mkpath(dirname(path))
    open(path, "w") do io
        write(io, "\ufeff")
        println(io, join((_csv_field(string(h)) for h in header), ";"))
        for r in rows
            println(io, join((_csv_field(_cell(v)) for v in r), ";"))
        end
    end
    @info "Saved $(basename(path)) ($(length(rows)) rows)"
    return path
end

"""Estimate, SE, t, p, significance stars and at-bound flag of parameter `i`."""
function _param_cells(inf::ParameterInference, i::Int)
    p = inf.p_values[i]
    return Any[_fl(inf.estimates[i], 6), _fl(inf.se[i], 6), _fl(inf.t_values[i], 3),
               _fp(p), _stars(p), Int(inf.at_bound[i])]
end

"""
Rows for the time parameters `gamma` of one fitted model (one row per mode with an
identifiable `gamma`). Values are per second, as stored in the fit.
"""
function time_rows(fit::Union{BasicModeChoiceFit,AdvancedModeChoiceFit}, variant::AbstractString)
    inf = fit.inference
    name2i = Dict(n => i for (i, n) in enumerate(inf.names))
    rows = Vector{Any}[]
    for mode in fit.mode_names
        i = get(name2i, "gamma_$mode", nothing)
        i === nothing && continue          # gamma not identifiable for this mode
        p = inf.p_values[i]
        push!(rows, Any[mode,
                        _fl(inf.estimates[i], 8), _fl(inf.se[i], 8),
                        _fl(inf.t_values[i], 3), _fp(p), _stars(p), Int(inf.at_bound[i])])
    end
    return rows
end

"""
Time parameters file of the given fit model.
`gamma_s` and `SE_s` are per second (V = eta + gamma * x, so gamma is negative).
"""
function save_time_table(fit, variant::AbstractString; out_dir::AbstractString)
    header = ["Modus", "gamma_s", "SE_s", "t", "p", "Signifikanz", "an_Schranke"]
    return _write_csv(joinpath(out_dir, "zeitparameter_$(variant).csv"), header, time_rows(fit, variant))
end

function _offset_header(fit; offset_columns = ["Offset", "SE", "t", "p", "Signifikanz", "an_Schranke"])
    header = ["Zonenindex", "Zonen_ID", "Nachfrage_Quelle", "Nachfrage_Ziel", "Nachfrage_Summe"]
    for k in eachindex(fit.mode_names)
        k == fit.reference_mode && continue
        append!(header, ["$(c)_$(fit.mode_names[k])" for c in offset_columns])
    end
    return header
end

"""
Offset file of the basic model: a single row with `eta` per non-reference mode
(relative to the reference mode).
"""
function save_offset_table(fit::BasicModeChoiceFit, variant::AbstractString;
                           out_dir::AbstractString, zone_ids)
    inf = fit.inference
    name2i = Dict(n => i for (i, n) in enumerate(inf.names))
    cells = Any[]
    for k in eachindex(fit.mode_names)
        k == fit.reference_mode && continue
        append!(cells, _param_cells(inf, name2i["eta_$(fit.mode_names[k])"]))
    end
    rows = [Any["", "", "", "", _fl(fit.n_trips, 3), cells...]]
    return _write_csv(joinpath(out_dir, "offsets_$(variant).csv"), _offset_header(fit), rows)
end

"""
Offset file of the advanced model: one row per zone with demand, sorted by zone ID.
Zones of the same parameter group share identical offsets. `zone_ids` maps zone
positions to zone IDs (second return value of `detect_zone_block`); if omitted, the
position is used as ID.
"""
function save_offset_table(fit::AdvancedModeChoiceFit, variant::AbstractString;
                           out_dir::AbstractString,
                           zone_ids::AbstractVector{<:Integer} =
                               collect(1:length(fit.grouping.zone_to_group)))
    gr = fit.grouping
    length(zone_ids) == length(gr.zone_to_group) ||
        error("`zone_ids` does not match the number of zones.")
    inf = fit.inference
    name2i = Dict(n => i for (i, n) in enumerate(inf.names))

    positions = findall(>(0), gr.zone_demand)
    sort!(positions; by = zp -> zone_ids[zp])

    rows = Vector{Any}[]
    for zp in positions
        g = gr.zone_to_group[zp]
        cells = Any[]
        for k in eachindex(fit.mode_names)
            k == fit.reference_mode && continue
            append!(cells, _param_cells(inf, name2i["zeta_$(fit.mode_names[k])_z$g"]))
        end
        push!(rows, Any[g, zone_ids[zp],
                        _fl(gr.out_demand[zp], 3), _fl(gr.in_demand[zp], 3),
                        _fl(gr.zone_demand[zp], 3), cells...])
    end
    return _write_csv(joinpath(out_dir, "offsets_$(variant).csv"), _offset_header(fit), rows)
end

"""Fixed number of decimals with decimal comma. Empty for `nothing`/NaN/Inf."""
function _fixed(v, nd::Int = 8)
    formatting = Dict(nd => Printf.Format("%.$(nd)f") for nd in 0:12)
    v === nothing && return ""
    f = Float64(v)
    isfinite(f) || return ""
    return replace(Printf.format(formatting[nd], f), "." => ",")
end

"""Scientific notation with decimal comma. Empty for NaN/Inf."""
function _sci(v, nd::Int = 8)
    formatting = Dict(nd => Printf.Format("%.$(nd)e") for nd in 0:12)
    f = Float64(v)
    isfinite(f) || return ""
    return replace(Printf.format(formatting[nd], f), "." => ",")
end

_default_zone_ids(fit::BasicModeChoiceFit) = Int[]
_default_zone_ids(fit::AdvancedModeChoiceFit) = collect(1:length(fit.grouping.zone_to_group))

"""Zone group index -> zone ID (or "Sammel" for the collective group)."""
_zone_lookup(::BasicModeChoiceFit, zone_ids) = Dict{Int,Any}()
function _zone_lookup(fit::AdvancedModeChoiceFit, zone_ids)
    gr = fit.grouping
    length(zone_ids) == length(gr.zone_to_group) ||
        error("`zone_ids` does not match the number of zones.")
    g2z = Dict{Int,Any}()
    for pos in findall(>(0), gr.zone_demand)
        g = gr.zone_to_group[pos]
        g2z[g] = g == gr.collective_group ? "Sammel" : zone_ids[pos]
    end
    gr.collective_group > 0 && (g2z[gr.collective_group] = "Sammel")
    return g2z
end

"""Split parameter names into `(type, mode, zone)`."""
function _parse_names(names, g2z)
    matched_name = r"^(zeta|eta|gamma)_(.+?)(?:_z(\d+))?$"
    param_type = Dict("eta" => "Konstante", "gamma" => "Zeit", "zeta" => "Offset")
    parsed = Tuple{String,String,Any}[]
    for nm in names
        m = match(matched_name, nm)
        m === nothing && error("Unexpected parameter name: $nm")
        tag, mode, g = m.captures
        zone = g === nothing ? "" : get(g2z, parse(Int, g), "")
        push!(parsed, (param_type[tag], String(mode), zone))
    end
    return parsed
end

# ------------------------------------------------------------
# OD residuals
# ------------------------------------------------------------
"""
Write `od_residuen_<variant>.csv`: one row per OD pair with demand >= `min_demand`.
`zone_ids` maps zone positions to zone IDs.
"""
function save_od_residuals_csv(res::VariantAnalysis; out_dir::AbstractString,
                               zone_ids::AbstractVector{<:Integer} =
                                   collect(1:maximum(max.(res.od_residuals.origin,
                                                          res.od_residuals.dest))),
                               min_demand::Float64 = 0.0)
    r = res.od_residuals
    modes = res.fit.mode_names
    header = ["Startzelle", "Zielzelle", "Distanz_m", "Nachfrage",
              "RMSE_OD", "TVD", "Impact_Personen"]
    for m in modes
        append!(header, ["obs_$m", "pred_$m", "abs_$m", "gew_$m"])
    end

    rows = Vector{Any}[]
    for i in findall(>=(min_demand), r.demand)
        row = Any[zone_ids[r.origin[i]], zone_ids[r.dest[i]],
                  _fixed(r.dist[i], 1), _fixed(r.demand[i], 3),
                  _fixed(r.rmse_od[i]), _fixed(r.tvd[i]), _fixed(r.impact[i], 3)]
        for k in eachindex(modes)
            ok = r.avail[i, k]
            push!(row, ok ? _fixed(r.obs[i, k]) : "",
                       ok ? _fixed(r.pred[i, k]) : "",
                       _fixed(r.abs_res[i, k]),
                       _fixed(r.wgt_res[i, k], 3))
        end
        push!(rows, row)
    end
    return _write_csv(joinpath(out_dir, "od_residuen_$(res.variant).csv"), header, rows)
end

# ------------------------------------------------------------
# Covariance matrix
# ------------------------------------------------------------
"""Write `kovarianz_<variant>.csv` (full covariance matrix, per-second `gamma` scale)."""
function save_kovarianz(fit::Union{BasicModeChoiceFit,AdvancedModeChoiceFit},
                        variant::AbstractString; out_dir::AbstractString)
    names = fit.inference.names
    C = fit.vcov
    size(C) == (length(names), length(names)) ||
        error("Covariance matrix not stored (was `compute_vcov = false` used?).")
    header = ["Parameter"; names]
    rows = [Any[names[i]; [_sci(C[i, j]) for j in eachindex(names)]] for i in eachindex(names)]
    return _write_csv(joinpath(out_dir, "kovarianz_$(variant).csv"), header, rows)
end

# ------------------------------------------------------------
# Correlation pairs
# ------------------------------------------------------------
"""
Write `korrelation_<variant>.csv`: parameter pairs (upper triangle) sorted by |r|.
All pairs are exported up to 50 parameters, otherwise only pairs with |r| > `corr_export_min`.
"""
function save_correlation_csv(fit::Union{BasicModeChoiceFit,AdvancedModeChoiceFit},
                              variant::AbstractString; out_dir::AbstractString,
                              zone_ids::AbstractVector{<:Integer} = _default_zone_ids(fit),
                              corr_export_min::Float64 = 0.5)
    names = fit.inference.names
    C = fit.curvature.correlation
    n = length(names)
    size(C) == (n, n) ||
        error("Correlation matrix not stored (was `compute_vcov = false` used?).")
    thr = n <= 50 ? 0.0 : corr_export_min
    parsed = _parse_names(names, _zone_lookup(fit, zone_ids))

    rows = Vector{Any}[]
    for i in 1:n-1, j in i+1:n
        abs(C[i, j]) > thr || continue
        push!(rows, Any[parsed[i]..., parsed[j]..., C[i, j]])
    end
    sort!(rows; by = r -> -abs(r[end]), alg = MergeSort)
    header = ["Typ_1", "Modus_1", "Zone_1", "Typ_2", "Modus_2", "Zone_2", "Korrelation"]
    return _write_csv(joinpath(out_dir, "korrelation_$(variant).csv"), header, rows)
end

# ------------------------------------------------------------
# Convergence history
# ------------------------------------------------------------
"""Write `konvergenz_<variant>.csv`: L-BFGS rounds and Newton polish iterations."""
function save_convergence_csv(fit::Union{BasicModeChoiceFit,AdvancedModeChoiceFit},
                              variant::AbstractString; out_dir::AbstractString)
    header = ["Phase", "Schritt", "Iterationen", "Stopkriterium",
              "NLL_pro_Person", "Schrittverbesserung Ende", "max_proj_Gradient"]
    rows = Vector{Any}[]
    for h in fit.optimization.restarts
        push!(rows, Any["L-BFGS (Fminbox)", h.round, h.nit, h.stop, h.nll, h.last_step, h.gmax])
    end
    for h in fit.optimization.polish
        push!(rows, Any["Newton-Politur", h.iter, "", "", h.nll, "", h.gmax])
    end
    return _write_csv(joinpath(out_dir, "konvergenz_$(variant).csv"), header, rows)
end

# ------------------------------------------------------------
# Distance classes (fit quality + bias/variance)
# ------------------------------------------------------------
"""Write `distanzklassen_<variant>.csv`."""
function save_distance_csv(res::VariantAnalysis; out_dir::AbstractString)
    modes = res.fit.mode_names
    K = length(modes)
    bias = Dict(b.label => b for b in res.bias_variance.by_class)

    header = ["Klasse", "von_m", "bis_m", "n_OD", "Nachfrage", "Anteil_Nachfrage",
              "NLL_P", "p_geom", "p_null", "Faktor", "rho2", "RMSE", "MAE", "maxDev",
              "Bias2", "Varianz", "Bias_Anteil"]
    append!(header, ["bias_$m" for m in modes])
    append!(header, ["beob_$m" for m in modes])
    append!(header, ["modell_$m" for m in modes])

    rows = Vector{Any}[]
    for r in res.distance
        row = Any[r.label, r.d_lo, r.d_hi, r.n_od, r.demand, r.demand_share,
                  r.nll_per_person, r.p_geom, r.p_geom_null, r.lift, r.rho2,
                  r.rmse, r.mae, r.max_abs_dev]
        b = get(bias, r.label, nothing)
        if b === nothing
            append!(row, fill("", 3 + K))
        else
            push!(row, b.bias2_total, b.var_total, b.bias_share)
            append!(row, b.bias)
        end
        append!(row, r.obs_share)
        append!(row, r.pred_share)
        push!(rows, row)
    end
    return _write_csv(joinpath(out_dir, "distanzklassen_$(res.variant).csv"), header, rows)
end

# ------------------------------------------------------------
# Model comparison
# ------------------------------------------------------------
_min_zone_demand(f::AdvancedModeChoiceFit) = f.grouping.min_zone_demand
_min_zone_demand(::BasicModeChoiceFit) = nothing

"""
Write `modellvergleich.csv` with one row per variant, sorted by NLL per person.
`dBIC_vs_absolute` refers to the variant named "absolute". `time_divisor` is only
written for documentation; it is not stored in the fits.
"""
function save_modellvergleich_csv(results::AbstractVector{VariantAnalysis};
                                  out_dir::AbstractString,
                                  time_divisor::Float64 = OptimizerSettings().time_divisor)
    isempty(results) && error("No results to compare.")
    modes = results[1].fit.mode_names
    ordered = sort(results; by = r -> r.fit.metrics.nll_per_person)
    base_i = findfirst(r -> endswith(r.variant, "_absolute"), results)
    base_bic = base_i === nothing ? nothing : results[base_i].fit.metrics.bic

    header = ["Variante", "Parameter", "NLL_P", "RMSE", "MAE", "BIC", "dBIC_vs_absolute",
              "LL", "LL_Null", "LL_Konst", "rho2_Konst", "LR", "LR_df", "LR_p", "phi",
              "Konvergenz", "Stopkriterium", "gmax_LBFGS", "gmax_Politur", "lambda_min",
              "Konditionszahl", "gtol_abgeleitet", "Newton_Restgewinn_LL",
              "Impact_gesamt", "Falsch_zugeordnet_Anteil",
              "MIN_ZONE_DEMAND", "TIME_DIVISOR"]
    append!(header, ["Marktanteil_beob_$m" for m in modes])
    append!(header, ["Marktanteil_Modell_$m" for m in modes])

    rows = Vector{Any}[]
    for r in ordered
        f = r.fit
        m, g, o, c = f.metrics, f.goodness, f.optimization, f.curvature
        imp = sum(r.od_residuals.impact)
        tot = sum(r.od_residuals.demand)
        mzd = _min_zone_demand(f)
        row = Any[r.variant, f.n_parameters,
                  m.nll_per_person, m.weighted_rmse, m.mae, m.bic,
                  base_bic === nothing ? "" : m.bic - base_bic,
                  m.loglikelihood, g.ll_null_equal, g.ll_constants_only, g.rho2_constants,
                  g.lr, g.lr_df, g.lr_p, g.dispersion.total,
                  f.converged ? "JA" : "NEIN", o.stop_reason,
                  o.gmax_lbfgs, o.gmax_final, c.lambda_min,
                  c.condition_number, c.gtol_derived, o.decrement_polish[2],
                  imp, tot > 0 ? imp / tot : "",
                  mzd === nothing ? "" : @sprintf("%g", mzd),
                  @sprintf("%g", time_divisor)]
        append!(row, m.market_obs)
        append!(row, m.market_pred)
        push!(rows, row)
    end
    return _write_csv(joinpath(out_dir, "modellvergleich.csv"), header, rows)
end

# ------------------------------------------------------------
# Convenience methods for VariantAnalysis
# ------------------------------------------------------------
save_kovarianz(r::VariantAnalysis; kw...) = save_kovarianz(r.fit, r.variant; kw...)
save_correlation_csv(r::VariantAnalysis; kw...) = save_correlation_csv(r.fit, r.variant; kw...)
save_convergence_csv(r::VariantAnalysis; kw...) = save_convergence_csv(r.fit, r.variant; kw...)

"""
Write all per-variant report files: OD residuals (if `full_diag`), covariance, correlation, convergence and distance classes.
"""
function save_variant_report(r::VariantAnalysis; out_dir::AbstractString,
                             zone_ids::AbstractVector{<:Integer} = _default_zone_ids(r.fit),
                             full_diag::Bool = true, min_demand::Float64 = 5.0,
                             compute_vcov::Bool = true)
    if full_diag
        isempty(zone_ids) ? save_od_residuals_csv(r; out_dir, min_demand) :
                            save_od_residuals_csv(r; out_dir, zone_ids, min_demand)
    end
    if compute_vcov
        save_kovarianz(r; out_dir)
    end
    save_correlation_csv(r; out_dir, zone_ids)
    save_convergence_csv(r; out_dir)
    save_distance_csv(r; out_dir)
    return nothing
end


# ------------------------------------------------------------
# Build travel time sheets from BPN result format
# ------------------------------------------------------------
"""
Build one travel time sheet per mode from the BPN result format.

If `nn_to_zone_path` is given, the keys of the travel time file are node pairs,
which are expanded to all zone pairs via the node-to-zone mapping.
Otherwise the keys are zone pairs already.
"""
function build_travel_time_matrix(travel_times_path, rows_columns_path, spread_sheet_path;
                                  nn_to_zone_path = nothing,
                                  mode_id_mapping = Dict(1 => "pedestrian", 2 => "bike", 3 => "car"))
    @info "Building travel time matrix."
    raw_tt = JSON.parsefile(travel_times_path)
    travel_times = Dict(_parse_pair(k) => Dict(parse(Int, i) => l for (i, l) in v)
                        for (k, v) in raw_tt)

    rc = JSON.parsefile(rows_columns_path; dicttype = Dict{String,Vector{Int}})
    demand_rows = rc["rows"]
    demand_columns = rc["columns"]

    # node -> zones (identity if no mapping is given)
    zones_of = if nn_to_zone_path === nothing
        node -> (node,)
    else
        nn = JSON.parsefile(nn_to_zone_path; dicttype = Dict{String,Vector{Int}})
        nn_to_zone = Dict(parse(Int, k) => v for (k, v) in nn)
        node -> get(() -> error("Node $node not found in node-to-zone mapping."), nn_to_zone, node)
    end

    row_idx = Dict(z => i for (i, z) in enumerate(demand_rows))
    col_idx = Dict(z => j for (j, z) in enumerate(demand_columns))

    # one matrix per mode, pre-filled with -1.0
    travel_times_df = Dict{String,Matrix{Float64}}(
        mode => fill(-1.0, length(demand_rows), length(demand_columns))
        for (_, mode) in mode_id_mapping)

    for ((o, d), od_travel_times) in travel_times
        for o_zone in zones_of(o)
            haskey(row_idx, o_zone) || error("Origin zone $o_zone not found in the demand rows.")
            i = row_idx[o_zone]
            for d_zone in zones_of(d)
                haskey(col_idx, d_zone) || error("Destination zone $d_zone not found in the demand columns.")
                j = col_idx[d_zone]
                for (mode_id, mode_tt) in od_travel_times
                    travel_times_df[mode_id_mapping[mode_id]][i, j] = mode_tt
                end
            end
        end
    end

    # export: one sheet per mode, in the order of mode_id_mapping
    mkpath(dirname(spread_sheet_path))
    XLSX.openxlsx(spread_sheet_path, mode = "w") do xf
        for (k, mode_id) in enumerate(sort(collect(keys(mode_id_mapping))))
            mode = mode_id_mapping[mode_id]
            sheet = k == 1 ? xf[1] : XLSX.addsheet!(xf)
            XLSX.rename!(sheet, mode)
            sheet["B1"] = permutedims(demand_columns)
            sheet["A2"] = reshape(demand_rows, :, 1)
            sheet["B2"] = travel_times_df[mode]
        end
    end
end


function build_variable_demand(mode_choice_parameters::BasicModeChoiceParameters, base_demand::Dict{Tuple{Int,Int},Float64}, output_file::String)      
    nbr_of_modes = length(mode_choice_parameters.travel_time_coefficients)
    vairable_demand = OrderedDict()
    for ((origin, destination), load) in base_demand
        od_parameters = OrderedDict{String,Any}("number_of_users" => load)
        for mode_id in 1:nbr_of_modes
            eta = mode_choice_parameters.mode_specific_constants[mode_id]
            beta = mode_choice_parameters.travel_time_coefficients[mode_id]
            od_parameters["$(mode_id)"] = OrderedDict("eta" => eta, "beta" => beta)
        end
        vairable_demand["($(origin), $(destination))"] = od_parameters
    end

    mkpath(dirname(output_file))
    open(output_file, "w") do io
        print(io, to_pretty_json(vairable_demand))
    end
end

function build_variable_demand(mode_choice_parameters::AdvancedModeChoiceParameters, base_demand::Dict{Tuple{Int,Int},Float64}, output_file::String)      
    nbr_of_modes = length(mode_choice_parameters.travel_time_coefficients)
    vairable_demand = OrderedDict()
    for ((origin, destination), load) in base_demand
        od_parameters = OrderedDict{String,Any}("number_of_users" => load)
        for mode_id in 1:nbr_of_modes
            o_idx = mode_choice_parameters.zone_mapping[origin]
            d_idx = mode_choice_parameters.zone_mapping[destination]
            eta = mode_choice_parameters.zone_specific_mode_constants[mode_id, o_idx] + mode_choice_parameters.zone_specific_mode_constants[mode_id, d_idx]
            beta = mode_choice_parameters.travel_time_coefficients[mode_id]
            od_parameters["$(mode_id)"] = OrderedDict("eta" => eta, "beta" => beta)
        end
        vairable_demand["($(origin), $(destination))"] = od_parameters
    end

    mkpath(dirname(output_file))
    open(output_file, "w") do io
        print(io, to_pretty_json(vairable_demand))
    end
end

function build_variable_demand(mode_choice_parameters_file::String, base_bpn_demand_file::String, output_file::String; mode_choice_model::Type{<:ModeChoiceParameters}=AdvancedModeChoiceParameters)
    mode_choice_parameters = load_mode_choice_parameters(mode_choice_parameters_file, mode_choice_model)

    base_demand_json = parse_trips(base_bpn_demand_file)
    base_demand = Dict{Tuple{Int,Int},Float64}((origin, destination) => 0.0 for (origin, destination) in keys(base_demand_json))
    for ((origin, destination), loads) in base_demand_json
        for (_, load) in loads
            if !(load isa Number) 
                load = load["number_of_users"]
            end
            base_demand[(origin, destination)] += load
        end
    end

    build_variable_demand(mode_choice_parameters, base_demand, output_file)
end