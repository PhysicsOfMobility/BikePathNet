using DrWatson
@quickactivate :BikePathNet
using XLSX
using CairoMakie
using Random
using StatsBase
using Printf
using Optim

function load_matrices(path::String; sheets=["Fuß", "Rad", "ÖV", "MIV"], N=1088)
    xf = XLSX.readxlsx(path)

    A = Array{Float64}(undef, N, N, length(sheets))

    for (k, s) in enumerate(sheets)
        data = xf[s][:][2:N+1, 2:N+1]
        A[:, :, k] = Float64.(data)
    end

    return A
end

function zone_parameter_comp(parameter; xlabel="Zone", ylabel="eta(n)", fig_label="Ridge sweep for zone parameters")
    fig = Figure(size = (500, 450), figure_padding=1)

    c = Dict("1E-02" => Makie.wong_colors()[1], "1E-03" => Makie.wong_colors()[2], "1E-04" => Makie.wong_colors()[3], "1E-05" => Makie.wong_colors()[4])
    for k in 1:4
        i, j = fldmod1(k, 2)
        ax = Axis(fig[i, j],
            title  = modes[k],
            titlesize = 8,
            xlabel = k in (3, 4) ? xlabel : "",
            xlabelsize = 8,
            ylabel = k in (1, 3) ? ylabel : "",
            ylabelsize = 8,
            xticklabelsize = 6,
            yticklabelsize = 6,
            )
        for ridge in [1e-2, 1e-3, 1e-4, 1e-5]
            ridge_str = @sprintf "%.0E" ridge
            x = 1:length(parameter[ridge_str][k, :])
            y = parameter[ridge_str][k, :]
            scatter!(ax, x, y;
                color = c[ridge_str], markersize = 5, strokewidth = 0, alpha = 0.75, label=ridge_str)
        end
        k in (1, 2) && hidexdecorations!(ax, grid = false)
        k in (2, 4) && hideydecorations!(ax, grid = false)
        k in (1) && Legend(fig[1:2, 3], ax, "ridge", titlesize = 8, framevisible = false, labelsize = 6)
    end
    linkaxes!(filter(x -> x isa Axis, fig.content)...)
    colgap!(fig.layout, 10)
    rowgap!(fig.layout, 10)


    Label(fig[0, 1:2], fig_label, fontsize = 8, font = :bold)

    return fig
end

function tt_parameter_comp(parameter; xlabel="Mode", ylabel="beta", xtick_labels=["walk", "bike", "PT", "car"], fig_label="Ridge sweep for travel time parameters")
    fig = Figure(size = (300, 450), figure_padding=1)
    c = Dict("1E-02" => Makie.wong_colors()[1], "1E-03" => Makie.wong_colors()[2], "1E-04" => Makie.wong_colors()[3], "1E-05" => Makie.wong_colors()[4])

    ax = Axis(fig[1, 1],
        xlabel = xlabel,
        xlabelsize = 8,
        ylabel = ylabel,
        ylabelsize = 8,
        xticks = (1:4, xtick_labels),
        xticklabelsize = 6,
        yticklabelsize = 6,
        )

    for ridge in [1e-2, 1e-3, 1e-4, 1e-5]
        ridge_str = @sprintf "%.0E" ridge
        x = 1:length(parameter[ridge_str])
        y = parameter[ridge_str]
        scatter!(ax, x, y;
            color = c[ridge_str], markersize = 5, strokewidth = 0, label=ridge_str)
    end

    Legend(fig[1, 2], ax, "Ridge", titlesize = 8, framevisible = false, labelsize = 6)
    Label(fig[0, 1], fig_label, fontsize = 8, font = :bold)

    return fig
end

function base_vs_optimal_prediction(base_pred, opt_pred, cval, flag;
                     demand_modes = ["walk", "bike", "PT", "car"],
                     n_points     = nothing,      # `nothing` ⇒ plot everything
                     seed         = 42,
                     x_label      = "share for base time",
                     y_label      = "share for optimal time",
                     colormap     = :viridis,
                     crange       = (0, 1),
                     cmap_label   = "distance [km]",
                     fig_label    = "Base time vs. Optimal time prediction",
                     shared_sel   = true,
                     )

    # ── eligible spatial positions ────────────────────────────────
    if shared_sel
        valid = dropdims(all(flag .> -1, dims = 3), dims = 3)
        cand  = findall(valid)

        sel = if n_points === nothing || n_points >= length(cand)
            cand
        else
            sample(Xoshiro(seed), cand, n_points; replace = false)
        end

        @info "Candidate positions: $(length(cand)) / $(length(valid)); plotting $(length(sel)) per layer"
    end

    fig = Figure(size = (500, 450), figure_padding=1)

    labels = ("a", "b", "c", "d")

    for k in 1:4
        i, j = fldmod1(k, 2)
        ax = Axis(fig[i, j],
            title  = demand_modes[k],
            titlesize = 8,
            xlabel = k in (3, 4) ? x_label : "",
            xlabelsize = 8,
            ylabel = k in (1, 3) ? y_label : "",
            ylabelsize = 8,
            aspect = AxisAspect(1),
            limits = (0, 1, 0, 1),
            xticks = 0:0.2:1,
            xticklabelsize = 6,
            yticks = 0:0.2:1,
            yticklabelsize = 6,
            )


        # ── per-layer fallback (independent sampling) ─────────────
        idx = if shared_sel
            sel
        else
            c2 = findall(view(flag, :, :, k) .> -0.5)
            (n_points === nothing || n_points >= length(c2)) ? c2 :
                sample(Xoshiro(seed + k), c2, n_points; replace = false)
        end

        isempty(idx) && continue

        x = [base_pred[s,  k] for s in idx]
        y = [opt_pred[s, k] for s in idx]
        c = [cval[s, k] for s in idx] / 1000

        scatter!(ax, x, y;
            color = c, colormap = colormap, colorrange = crange,
            markersize = 2.5, strokewidth = 0, alpha = 0.6)

        lines!(ax, [0, 1], [0, 1];
               color = "#808080", linestyle = :dash, linewidth = 1.5)
        
        text!(ax, 0.02, 0.99;
              text   = labels[k],
              space  = :relative,          # axis-fraction coordinates
              align  = (:left, :top),
              fontsize = 8,
              font   = :bold,
              color  = :black) 

        k in (1, 2) && hidexdecorations!(ax)
        k in (2, 4) && hideydecorations!(ax)
    end

    Colorbar(fig[1:2, 3]; colormap = colormap, colorrange = crange,
             label = cmap_label, labelsize = 8, width = 15,
             height = Relative(0.6), ticks = 0:2:24, ticklabelsize = 6)

    colgap!(fig.layout, 10)
    rowgap!(fig.layout, 10)
    if !isnothing(fig_label)
        Label(fig[0, 1:2], fig_label, fontsize = 8, font = :bold)
    end

    return fig
end

function base_vs_optimal_prediction_total(base_total_share, opt_total_share; xlabel="Mode", ylabel="Total share", xtick_labels=["walk", "bike", "PT", "car"], fig_label="Base time vs. Optimal time prediction")
    n = length(base_total_share)

    fig = Figure(size = (300, 450), figure_padding=1)

    ax = Axis(fig[1, 1],
        xlabel = xlabel,
        xlabelsize = 8,
        ylabel = ylabel,
        ylabelsize = 8,
        limits = (nothing, nothing, 0, 0.4),
        xticks = (1:n, xtick_labels),
        yticks = 0:0.05:0.4,
        xticklabelsize = 6,
        yticklabelsize = 6,
        )
    
    # --- arrows first, so the markers are drawn on top ---
    xs = Float64.(1:n)
    ys = Float64.(base_total_share)
    us = zeros(n)                                   # no horizontal component
    vs = Float64.(opt_total_share) .- ys            # vertical delta

    dir_colors = [d >= 0 ? :seagreen : :firebrick for d in vs]
    arrows2d!(ax, xs, ys, us, vs; color=dir_colors, shaftwidth = 1.2, tiplength = 8, tipwidth = 6)

    mid_y  = ys .+ vs ./ 2
    labels = [string(round(d, digits = 3)) for d in vs]
    aligns  = [i == n ? (:right, :center) : (:left, :center) for i in 1:n]
    offsets = [i == n ? (-8, 0) : (8, 0) for i in 1:n]
    text!(ax, xs, mid_y; text = labels, align = aligns, offset = offsets,
        fontsize = 6, color = dir_colors)

    scatter!(ax, 1:n, base_total_share;
             color = Makie.wong_colors()[1], markersize = 5, strokewidth = 0, label="base")
    scatter!(ax, 1:n, opt_total_share;
             color = Makie.wong_colors()[2], markersize = 5, strokewidth = 0, label="optimal")

    Legend(fig[1, 2], ax, "Prediction", titlesize = 8, framevisible = false, labelsize = 6)
    Label(fig[0, 1], fig_label, fontsize = 8, font = :bold)

    return fig
end

function parity_grid(pred, ref_normed, ref, cval, flag;
                     n_points   = nothing,      # `nothing` ⇒ plot everything
                     seed       = 42,
                     colormap   = :viridis,
                     crange     = (0, 1),
                     smax       = 100,
                     fig_label  = "Observed vs. Predicted",
                     shared_sel = true,
                     )

    # ── eligible spatial positions ────────────────────────────────
    if shared_sel
        valid = dropdims(all(flag .> -1, dims = 3), dims = 3)
        cand  = findall(valid)

        sel = if n_points === nothing || n_points >= length(cand)
            cand
        else
            sample(Xoshiro(seed), cand, n_points; replace = false)
        end

        @info "Candidate positions: $(length(cand)) / $(length(valid)); plotting $(length(sel)) per layer"
    end

    fig = Figure(size = (500, 450), figure_padding=1)

    for k in 1:4
        i, j = fldmod1(k, 2)
        ax = Axis(fig[i, j],
            title  = modes[k],
            titlesize = 8,
            xlabel = k in (3, 4) ? "observed share" : "",
            xlabelsize = 8,
            ylabel = k in (1, 3) ? "predicted share" : "",
            ylabelsize = 8,
            aspect = AxisAspect(1),
            limits = (0, 1, 0, 1),
            xticks = 0:0.2:1,
            xticklabelsize = 6,
            yticks = 0:0.2:1,
            yticklabelsize = 6,
            )

        # ── per-layer fallback (independent sampling) ─────────────
        idx = if shared_sel
            sel
        else
            c2 = findall(view(flag, :, :, k) .> -0.5)
            (n_points === nothing || n_points >= length(c2)) ? c2 :
                sample(Xoshiro(seed + k), c2, n_points; replace = false)
        end

        isempty(idx) && continue

        x = [ref_normed[s,  k] for s in idx]
        y = [pred[s, k] for s in idx]
        c = [cval[s, k] for s in idx] / 1000
        s = 1.5 .+ 40 * ([ref[s,  k] for s in idx] / smax) .^ 0.4

        rmse_mode = round(rmsd(x, y), digits = 3)
        text!(ax, 0.01, 0.95; text = "RMSE $(modes[k]) $rmse_mode", fontsize = 6)

        scatter!(ax, x, y;
            color = c, colormap = colormap, colorrange = crange,
            markersize = s, strokewidth = 0, alpha = 0.6)

        lines!(ax, [0, 1], [0, 1];
               color = :red, linestyle = :dash, linewidth = 1.5)

        k in (1, 2) && hidexdecorations!(ax)
        k in (2, 4) && hideydecorations!(ax)
    end

    Colorbar(fig[1:2, 3]; colormap = colormap, colorrange = crange,
             label = "distance [km]", labelsize = 8, width = 15,
             height = Relative(0.6), ticks = 0:2:24, ticklabelsize = 6)

    colgap!(fig.layout, 10)
    rowgap!(fig.layout, 10)
    rmse_total = round(rmsd(ref_normed, pred), digits = 3)
    fig_label_rmse = "$(fig_label), total RMSE $rmse_total"
    Label(fig[0, 1:2], fig_label_rmse, fontsize = 8, font = :bold)

    return fig
end

base_save = "dd_aura"
modes = ["walk", "bike", "PT", "car"]
reference_mode = 4
demand_zones = 617

mkpath(plotsdir(base_save))

demand_sheets = datadir("raw", base_save, "$(base_save)_Nachfragematrizen.xlsx")
tt_base_sheets = datadir("raw", base_save, "$(base_save)_Reisezeitmatrizen.xlsx")
tt_opt_sheets = datadir("raw", base_save, "$(base_save)_Reisezeitmatrizen_optimal.xlsx")
distance_sheets = datadir("raw", base_save, "$(base_save)_Distanzmatrizen.xlsx")

od_traveltime_base = load_matrices(tt_base_sheets; N=demand_zones)   # N x N x K, -1 marks an unavailable mode
od_traveltime_optimal = load_matrices(tt_opt_sheets; N=demand_zones)
od_modeshare  = load_matrices(demand_sheets; N=demand_zones)  # N x N x K, absolute trip counts
od_modeshare_normed = od_modeshare ./ sum(od_modeshare, dims=3)
mask = [i != j for i in axes(od_modeshare_normed, 1), j in axes(od_modeshare_normed, 2)]   # N×N Bool-Matrix
od_modeshare_normed = od_modeshare_normed .* mask       # broadcastet über dims=3 
replace!(od_modeshare_normed, NaN => 0.0)                       

od_distances = load_matrices(distance_sheets; N=demand_zones) 

basic_parameters_file = datadir("raw", base_save, "$(base_save)_basic_mode_choice_parameter.json")
basic_parameters = load_mode_choice_parameters(basic_parameters_file, BikePathNet.BasicModeChoiceParameters) 
pred_basic = BikePathNet.predict_mode_shares(basic_parameters, od_traveltime_base)

advanced_parameters_file = datadir("raw", base_save, "$(base_save)_advanced_mode_choice_parameter.json")
advanced_parameters = load_mode_choice_parameters(advanced_parameters_file, BikePathNet.AdvancedModeChoiceParameters) 

pred_advanced_base = BikePathNet.predict_mode_shares(advanced_parameters, od_traveltime_base)
replace!(pred_advanced_base, NaN => 0.0)
absolute_mode_share_pred_advanced_base = sum(od_modeshare, dims=3) .* pred_advanced_base
total_mode_share_pred_advanced_base = vec(sum(absolute_mode_share_pred_advanced_base, dims=1:2)) / sum(absolute_mode_share_pred_advanced_base)

pred_advanced_optimal = BikePathNet.predict_mode_shares(advanced_parameters, od_traveltime_optimal)
replace!(pred_advanced_optimal, NaN => 0.0)
absolute_mode_share_pred_advanced_optimal = sum(od_modeshare, dims=3) .* pred_advanced_optimal
total_mode_share_pred_advanced_optimal = vec(sum(absolute_mode_share_pred_advanced_optimal, dims=1:2)) / sum(absolute_mode_share_pred_advanced_optimal)

set_theme!(Axis = (xgridvisible = false, ygridvisible = false), fonts = (; regular = "Noto Sans", bold = "Noto Sans Bold"),)

keep_all = vec(od_traveltime_base) .> -1
clims = extrema(vec(od_distances)[keep_all] / 1000)
mlim = maximum(vec(od_modeshare)[keep_all])

total_size = length(vec(od_traveltime_base[:, :, 1])[vec(od_traveltime_base[:, :, 1]) .> -1])
sample_size = 60_000
sample_size_str = @sprintf "%.1E" sample_size

fig_basevopt = base_vs_optimal_prediction(pred_advanced_base, pred_advanced_optimal, od_distances, od_traveltime_base;
                demand_modes = ["pedestrian", "bike", "PT", "car"],
                x_label = "modal share in the base state",
                y_label = "modal share in the optimal state",
                crange = clims,
                cmap_label = "distance (geodesic) [km]",
                fig_label = "Base time vs. Optimal time prediction $(total_size) od-pairs"
                )
save(plotsdir("scatter_base_v_optimal_time_prediction.png"), fig_basevopt; px_per_unit = 4)

fig_basevopt_total = base_vs_optimal_prediction_total(total_mode_share_pred_advanced_base, total_mode_share_pred_advanced_optimal; xlabel="Mode", ylabel="Total share", xtick_labels=["walk", "bike", "PT", "car"], fig_label="Base time vs. Optimal time prediction \n ridge = $(ridge_str), $(total_size) od-pairs")
save(plotsdir(base_save, "scatter_base_v_optimal_time_prediction_total.png"), fig_basevopt_total; px_per_unit = 2)

fig_basic_sample = parity_grid(pred_basic, od_modeshare_normed, od_modeshare, od_distances, od_traveltime_base; n_points=sample_size, crange=clims, smax=mlim, fig_label="Observed vs. Predicted \n $(sample_size) out of $(total_size) od-pairs")
save(plotsdir(base_save, "scatter_obs_pred_absolute_basic_subsample_$(sample_size_str).png"), fig_basic_sample; px_per_unit = 2)
fig_basic = parity_grid(pred_basic, od_modeshare_normed, od_modeshare, od_distances, od_traveltime_base; crange=clims, smax=mlim, fig_label="Observed vs. Predicted \n $(total_size) od-pairs")
save(plotsdir(base_save, "scatter_obs_pred_absolute_basic.png"), fig_basic; px_per_unit = 2)

fig_advanced_sample = parity_grid(pred_advanced_base, od_modeshare_normed, od_modeshare, od_distances, od_traveltime_base; n_points = sample_size, crange=clims, smax=mlim, fig_label="Observed vs. Predicted \n$(sample_size) out of $(total_size) od-pairs")
save(plotsdir(base_save, "scatter_obs_pred_absolute_advanced_subsample_$(sample_size_str).png"), fig_advanced_sample; px_per_unit = 2)
fig_advanced = parity_grid(pred_advanced_base, od_modeshare_normed, od_modeshare, od_distances, od_traveltime_base; crange=clims, smax=mlim, fig_label="Observed vs. Predicted \n $(total_size) od-pairs")
save(plotsdir(base_save, "scatter_obs_pred_absolute_advanced.png"), fig_advanced; px_per_unit = 2)