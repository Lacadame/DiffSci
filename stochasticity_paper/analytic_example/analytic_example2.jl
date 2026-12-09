using CairoMakie

# Gaussian model and bang-bang search from analytic_example.jl.
# The variance of the solution \{X_t\}_t of the VE forward equation
# dX_t = σ dW_t
# with initial condition
# X_0 ∼ 𝒩(μ₀, σ₀^2)
# (the mean is always 𝔼[X_t] = μ₀)
sigmasq_ve(t, p) = p.σ₀^2 + p.σ^2 * t

# The variance of the solution \{X_t\}_t of the EDM forward equation
# dX_t = σ√(2t) dW_t
# with initial condition
# X_0 ∼ 𝒩(μ₀, σ₀^2)
# (the mean is always 𝔼[X_t] = μ₀)
sigmasq_edm(t, p) = p.σ₀^2 + p.σ^2 * t^2

# The variance depending on the diffusion schedule

sigmasq(t, p) = p.schd == :edm ?
    sigmasq_edm(t, p) :
    p.schd == :ve ?
    sigmasq_ve(t, p) :
    zero(t)

sigmabarsq(τ, p) = sigmasq(p.T - τ, p)

# Section 5, equation (42), with forward time t = T - τ.
# The mean square error in the score when using
# the approximate score
# s = - ( x - μθ ) / ( αθ σ(t)^2 )
score_error_mse(t, p) = ( p.μθ - p.μ₀ )^2 / ( p.αθ^2 * sigmasq(t, p)^2 ) + ( 1 - 1 / p.αθ )^2 / sigmasq(t, p)

# Mean of the approximate reverse equation with starting condition
# X̃_{τ = 0} ∼ 𝒩(μ_T, βT σ(T)^2)
mutilde(τ, p) = p.μθ + ( sigmabarsq(τ, p) / sigmabarsq(0, p) )^( (1 + p.γ)/2p.αθ ) * ( p.μT - p.μθ )

# Variance of the reverse approximate equation with starting condition
# X̃_{τ = 0} ∼ 𝒩(μT, βT σ(T)^2)
function sigmatildesq(τ, p)
    (; αθ, γ, βT) = p
    s = sigmabarsq(τ, p)
    if s ≈ 0.0
        return 0.0
    else
        r = sigmabarsq(0.0, p) / s
        if 1 + γ ≈ αθ
            return s * ( βT + γ * log(r) )
        else
            return s * ( γ * αθ / ( 1 + γ - αθ ) + (βT  - γ * αθ / ( 1 + γ - αθ ) ) * ( r )^( 1 - (1 + γ)/αθ ) )
        end
    end
end

# KL divergence H(p | q) with p ∼ 𝒩(p.μ, p.σ²), q ∼ 𝒩(q.μ, q.σ²)
kldivergence_normals(p, q) = (1/2) * ( ( p.σ² + (p.μ - q.μ)^2 ) / q.σ² - log( p.σ² / q.σ² ) - 1 )

# mode-seeking KL divergence H(p̃_τ̃ | p̄_τ)
kldivergence_normals(τ̃, τ, p) = kldivergence_normals((μ=mutilde(τ̃, p), σ²=sigmatildesq(τ̃, p)), (μ=p.μ₀, σ²=sigmabarsq(τ, p)))
#kldivergence_normals(τ̃, τ, p) = (1/2) * ( ( sigmatildesq(τ̃, p) + ( p.μ₀ - mutilde(τ̃, p) )^2 ) / sigmabarsq(τ, p) - log( sigmatildesq(τ̃, p) / sigmabarsq(τ, p) ) - 1 )

# cover KL divergence H(p̄_τ | p̃_τ̃)
kldivergencerev_normals(τ̃, τ, p) = kldivergence_normals((μ=p.μ₀, σ²=sigmabarsq(τ, p)), (μ=mutilde(τ̃, p), σ²=sigmatildesq(τ̃, p)))

# Generalized mean and variance on a segment [τ₀, τ] with constant γ,
# starting from mean m₀ and variance v₀ at reverse time τ₀.
function mutilde_segment(τ, τ₀, m₀, γ, p)
    s  = sigmabarsq(τ, p)
    s₀ = sigmabarsq(τ₀, p)
    s₀ ≈ 0.0 && return p.μθ
    return p.μθ + (s / s₀)^((1 + γ) / (2p.αθ)) * (m₀ - p.μθ)
end

function sigmatildesq_segment(τ, τ₀, v₀, γ, p)
    (; αθ) = p
    s  = sigmabarsq(τ, p)
    s ≈ 0.0 && return 0.0
    s₀ = sigmabarsq(τ₀, p)
    s₀ ≈ 0.0 && return 0.0
    r = s₀ / s
    β = v₀ / s₀
    if 1 + γ ≈ αθ
        return s * (β + γ * log(r))
    else
        return s * (γ * αθ / (1 + γ - αθ) + (β - γ * αθ / (1 + γ - αθ)) * r^(1 - (1 + γ) / αθ))
    end
end

# Terminal (mean, variance) for a bang-bang schedule:
#   γ = γ₁ on [0, τs],  γ = γ₂ on [τs, T]
function bangbang_terminal(τs, γ₁, γ₂, p)
    # Initial conditions at τ = 0
    m₀ = p.μT
    v₀ = p.βT * sigmabarsq(0.0, p)

    # Phase 1: γ₁ from 0 to τs
    if τs ≤ 0
        m₁, v₁ = m₀, v₀
    else
        m₁ = mutilde_segment(τs, 0.0, m₀, γ₁, p)
        v₁ = sigmatildesq_segment(τs, 0.0, v₀, γ₁, p)
    end

    # Phase 2: γ₂ from τs to T
    if τs ≥ p.T
        return m₁, v₁
    else
        mf = mutilde_segment(p.T, τs, m₁, γ₂, p)
        vf = sigmatildesq_segment(p.T, τs, v₁, γ₂, p)
        return mf, vf
    end
end

# Optimal bang-bang KL for a given γ_max.
# Searches over both orderings (det→stoch and stoch→det)
# and all switching times τs ∈ [0, T].
# Returns:
#   result.fwd        (optimal forward KL value)
#   result.rev        (optimal reverse KL value)
#   result.τs_fwd     (switching time for forward KL optimum)
#   result.τs_rev     (switching time for reverse KL optimum)
#   result.order_fwd  ((γ₁, γ₂): which ordering, e.g. (0.0, γ_max) = det→stoch)
#   result.order_rev  (same for reverse KL)
function optimal_bangbang_kl(γ_max, p; npts = 100)
    target = (μ = p.μ₀, σ² = sigmabarsq(p.T, p))
    τ_grid = range(0.0, p.T, length = npts)

    best_fwd = Inf
    best_rev = Inf
    τs_fwd = 0.0
    τs_rev = 0.0
    order_fwd = (0.0, γ_max)
    order_rev = (0.0, γ_max)

    for τs in τ_grid
        for (γ₁, γ₂) in ((0.0, γ_max), (γ_max, 0.0))
            mf, vf = bangbang_terminal(τs, γ₁, γ₂, p)
            vf ≤ 0 && continue
            q = (μ = mf, σ² = vf)
            fwd = kldivergence_normals(q, target)
            rev = kldivergence_normals(target, q)
            if fwd < best_fwd
                best_fwd = fwd
                τs_fwd = τs
                order_fwd = (γ₁, γ₂)
            end
            if rev < best_rev
                best_rev = rev
                τs_rev = τs
                order_rev = (γ₁, γ₂)
            end
        end
    end

    return (fwd = best_fwd, rev = best_rev,
            τs_fwd = τs_fwd, τs_rev = τs_rev,
            order_fwd = order_fwd, order_rev = order_rev)
end


# KL-rate terms evaluated at an explicit Gaussian state (μ, σ²) for p̃_τ.
# These coincide with klrate_e / klrate_d when (μ, σ²) = (mutilde(τ,p), sigmatildesq(τ,p)).
function klrate_e_mv(τ, μ, σ², p)
    s̃ = σ²
    s̄ = sigmabarsq(τ, p)
    (1 / p.αθ - 1) * (1 / s̃ - 1 / s̄) * s̃ / s̄ -
        ( (μ - p.μθ) / p.αθ - μ + p.μ₀ ) * (μ - p.μ₀) / s̄^2
end

function klrate_d_mv(τ, μ, σ², p)
    s̃ = σ²
    s̄ = sigmabarsq(τ, p)
    (1 / s̃ - 1 / s̄)^2 * s̃ + (μ - p.μ₀)^2 / s̄^2
end

# r_e, r_d for dH(p̃_τ|p̄_τ)/dτ (expectations under p̃_τ).
klrate_instantaneous_expectation_fwd(τ, μ, σ², p) = klrate_d_mv(τ, μ, σ², p) - klrate_e_mv(τ, μ, σ², p)

# r_e, r_d for dH(p̄_τ|p̃_τ)/dτ (expectations under p̄_τ).
# With ε(x) = c0 (x - μ₀) + c1 and ∇log(p̃/p̄)(x) = -a (x - μ₀) + d/σ̃²,
# integrating against p̄ = 𝒩(μ₀, σ̄²) gives the closed forms below.
function klrate_rev_e_mv(τ, μ, σ², p)
    s̃ = σ²
    s̄ = sigmabarsq(τ, p)
    d = μ - p.μ₀
    a = 1 / s̃ - 1 / s̄
    c0 = (1 - 1 / p.αθ) / s̄
    c1 = (p.μθ - p.μ₀) / (p.αθ * s̄)
    -c0 * a * s̄ + c1 * d / s̃
end

function klrate_rev_d_mv(τ, μ, σ², p)
    s̃ = σ²
    s̄ = sigmabarsq(τ, p)
    a = 1 / s̃ - 1 / s̄
    d = μ - p.μ₀
    a^2 * s̄ + d^2 / s̃^2
end

klrate_instantaneous_expectation_rev(τ, μ, σ², p) =
    klrate_rev_d_mv(τ, μ, σ², p) - klrate_rev_e_mv(τ, μ, σ², p)

# Bang-bang γ*(τ): minimize dH/dτ at each τ; γ_max when r_d > r_e (same sign logic for fwd and rev).
optimal_instantaneous_gamma(τ, μ, σ², p, γ_max; direction = :fwd) =
    (direction == :fwd ? klrate_instantaneous_expectation_fwd : klrate_instantaneous_expectation_rev)(τ, μ, σ², p) > 0 ? γ_max : 0.0

# Piecewise-constant myopic schedule on a τ grid; propagates (μ, σ²) with the segment formulas.
function instantaneous_gamma_schedule(γ_max, p; npts = 1000, direction = :fwd)
    τ_grid = collect(range(0.0, p.T, length = npts))
    γ_piece = zeros(npts - 1)

    m = p.μT
    v = p.βT * sigmabarsq(0.0, p)

    for k in 1:npts - 1
        τ₀ = τ_grid[k]
        τ₁ = τ_grid[k + 1]
        τ_mid = (τ₀ + τ₁) / 2
        γ_piece[k] = optimal_instantaneous_gamma(τ_mid, m, v, p, γ_max; direction = direction)
        m = mutilde_segment(τ₁, τ₀, m, γ_piece[k], p)
        v = sigmatildesq_segment(τ₁, τ₀, v, γ_piece[k], p)
    end

    γfun(τ) = begin
        τ ≤ 0 && return γ_piece[1]
        τ ≥ p.T && return γ_piece[end]
        for k in 1:npts - 1
            τ ≤ τ_grid[k + 1] && return γ_piece[k]
        end
        γ_piece[end]
    end

    return (γfun = γfun, τ_grid = τ_grid, γ_piece = γ_piece, mf = m, vf = v)
end

# Bang-bang γ(τ) from optimal_bangbang_kl (single switch, :fwd or :rev objective).
function bangbang_gammafun(result_bb, direction::Symbol)
    τs = direction == :fwd ? result_bb.τs_fwd : result_bb.τs_rev
    order = direction == :fwd ? result_bb.order_fwd : result_bb.order_rev
    γfun(τ) = τ < τs ? order[1] : order[2]
    return γfun
end

# H(p̃_τ | p̄_τ) (or reverse) along a time-dependent γ(τ) schedule.
function kldivergence_evolution(γfun, p; npts = 1000, direction = :fwd)
    τ_grid = range(0.0, p.T, length = npts)
    target_at(τ) = (μ = p.μ₀, σ² = sigmabarsq(τ, p))

    m = p.μT
    v = p.βT * sigmabarsq(0.0, p)
    kl_vals = Vector{Float64}(undef, npts)

    q = (μ = m, σ² = v)
    kl_vals[1] = direction == :fwd ?
        kldivergence_normals(q, target_at(0.0)) :
        kldivergence_normals(target_at(0.0), q)

    for k in 1:length(τ_grid) - 1
        τ₀ = τ_grid[k]
        τ₁ = τ_grid[k + 1]
        γ  = γfun((τ₀ + τ₁) / 2)
        m = mutilde_segment(τ₁, τ₀, m, γ, p)
        v = sigmatildesq_segment(τ₁, τ₀, v, γ, p)
        q = (μ = m, σ² = v)
        kl_vals[k + 1] = direction == :fwd ?
            kldivergence_normals(q, target_at(τ₁)) :
            kldivergence_normals(target_at(τ₁), q)
    end

    return (τ = collect(τ_grid), kl = kl_vals)
end

const GENERATED_COLOR = Cycled(2)  # orange
const TARGET_COLOR = Cycled(1)     # blue

function plot_kl!(slot, p, γrange, times)
    ax = Axis(slot;
        title = L"$\mu_T = $ %$(p.μT), $\beta_T = $ %$(p.βT), $\mu_\theta = $ %$(p.μθ), $\alpha_\theta = $ %$(p.αθ)",
        xlabel = L"\gamma", ylabel = "KL", limits = (0, last(γrange), 0, 0.2),
        xlabelsize = 16, ylabelsize = 16, titlesize = 19,
    )
    fwd = lines!(ax, γrange, γ -> kldivergence_normals(p.T, p.T, (; p..., γ)); color = GENERATED_COLOR)
    rev = lines!(ax, γrange, γ -> kldivergencerev_normals(p.T, p.T, (; p..., γ)); color = TARGET_COLOR)

    bb = optimal_bangbang_kl(last(γrange), p)
    fwd_opt = hlines!(ax, [bb.fwd]; color = GENERATED_COLOR, linestyle = (:dash, :loose))
    rev_opt = hlines!(ax, [bb.rev]; color = TARGET_COLOR, linestyle = (:dash, :loose))
    inset = Axis(slot;
        width = Relative(0.4), height = Relative(0.2), halign = 0.9, valign = 0.8,
        title = L"bang-bang $\gamma(t)$", xlabel = L"t", ylabel = L"\gamma",
        xlabelsize = 16, ylabelsize = 16, titlesize = 16, xticklabelsize = 12, yticklabelsize = 12,
        xticks = 0:p.T/3:p.T, yticks = [0, last(γrange)], limits = (0, p.T, -1.6, last(γrange) + 1.6),
    )
    lines!(inset, times, t -> bb.order_fwd[p.T - t < bb.τs_fwd ? 1 : 2]; color = GENERATED_COLOR)
    lines!(inset, times, t -> bb.order_rev[p.T - t < bb.τs_rev ? 1 : 2]; color = TARGET_COLOR)
    return [fwd, rev, fwd_opt, rev_opt]
end

# Each column pairs cases with the same p_t-weighted score MSE.
const SCORE_COLUMNS = (
    (αθ = 0.9, upper = (μθ = -0.4, βT = 0.2), lower = (μθ = -0.4, βT = 1.2)),
    (αθ = 1.1, upper = (μθ =  0.4, βT = 1.4), lower = (μθ = -0.4, βT = 1.2)),
    (αθ = 1.1, upper = (μθ =  0.4, βT = 0.1), lower = (μθ = -0.4, βT = 0.2)),
    (αθ = 1.3, upper = (μθ =  0.4, βT = 0.6), lower = (μθ = -0.4, βT = 1.2)),
)

function score_cases(base)
    return map(SCORE_COLUMNS) do column
        common = (; base..., μT = 1.0, column.αθ)
        (; upper = (; common..., column.upper...), lower = (; common..., column.lower...))
    end
end

function save_kl_in_gamma(base, columns, times, outdir)
    γrange = 0.0:0.1:5.0
    schedule = uppercase(string(base.schd))
    fig = Figure(size = (1600, 1110))
    titlelayout = GridLayout(fig[0, 1], halign = :left, tellwidth = false)
    Label(titlelayout[1, 1], L"Dependence on the final KL divergences on $\gamma$, $T=%$(Int(base.T))$ (%$schedule)",
          halign = :left, fontsize = 28)
    Label(fig[3, 1:4], L"Score errors$$", halign = :left, fontsize = 24, tellwidth = false)
    mse_axes = Axis[]
    for (j, (upper, lower)) in enumerate(columns)

        # The prior does not enter Eq. (42). Equal αθ and equal |μθ - μ₀| give
        # identical coefficients of 1/σ(t)^2 and 1/σ(t)^4 in both rows.
        shared_mse = [score_error_mse(t, lower) for t in times]
        @assert all(isapprox(score_error_mse(t, upper), mse) for (t, mse) in zip(times, shared_mse))
        curves = plot_kl!(fig[1, j], upper, γrange, times)
        plot_kl!(fig[2, j], lower, γrange, times)
        ax = Axis(fig[4, j]; xlabel = L"t", ylabel = L"\mathbb{E}_{p_t}[\epsilon_t^2]",
                  title = L"Score MSE ($\alpha = %$(upper.αθ)$)", titlesize = 19,
                  limits = (0, base.T, 0, nothing), xticks = 0:2:base.T,
                  xlabelsize = 16, ylabelsize = 16)
        push!(mse_axes, ax)
        lines!(ax, times, shared_mse; color = :black, linewidth = 2)
        if j == 1
            Legend(titlelayout[2, 1], curves, [
                L"$H(\tilde{p}_T | p_0)$ with constant $\gamma$",
                L"$H(p_0 | \tilde{p}_T)$ with constant $\gamma$",
                L"$H(\tilde{p}_T | p_0)$ with optimal bang-bang $\gamma(t)$",
                L"$H(p_0 | \tilde{p}_T)$ with optimal bang-bang $\gamma(t)$",
            ]; orientation = :horizontal, halign = :left, framevisible = false, labelsize = 20)
        end
    end
    linkyaxes!(mse_axes...)
    rowsize!(fig.layout, 4, Relative(0.24))
    save(joinpath(outdir, "analytic_KL_in_gamma_minimal_$(schedule).png"), fig)
end

function save_musigma_evolution(base, columns, tt, outdir)
    (; μ₀, σ₀, σ, T) = base
    diffusion_schedule = uppercase(string(base.schd))
    γs = (0.0, 0.3, 1.0, 5.0)
    trimarker = BezierPath([MoveTo(0, 0), LineTo(0.5, -1), LineTo(-0.5, -1), ClosePath()])
    μmin, μmax = extrema(μ for column in columns for p in column for μ in (p.μθ, p.μT))
    μspan = μmax - μmin
    μs = LinRange(μmin - 0.5μspan, μmax + 0.5μspan, 200)
    σs = LinRange(0.1σ₀, 1.2√(σ₀^2 + σ^2 * max(T, T^2)), 200)
    ax_aspect = (last(σs) - first(σs)) / (last(μs) - first(μs))
    kldivs = [kldivergence_normals((μ=x, σ²=y^2),(μ=μ₀, σ²=σ₀^2)) for x in μs, y in σs]
    f = Figure(size = (1600, 800))
    titlelayout = GridLayout(f[0, 1], halign = :left, tellwidth = false)
    Label(titlelayout[1, 1], L"Evolution in parameter space $(\mu,\,\sigma)$ with $\mu_0 = $ %$μ₀, $\sigma_0 = $ %$σ₀, $T = $ %$T (%$diffusion_schedule)", halign = :left, fontsize = 28)
    Label(titlelayout[2, 1], L"with the contour levels of $H(\tilde{p}_T | \bar{p}_0)$; \;\; inset: $\mathrm{sign}\, r_e(\tau) = \mathrm{sign}\, \mathbb{E}_{\tilde{p}_\tau}[\epsilon_\tau \cdot \nabla\log(\tilde{p}_\tau/\bar{p}_\tau)]$", halign = :left, fontsize = 24)

    lks = Vector{Any}(undef, length(γs) + 1)
    γrange = LinRange(0.0, 100.0, 100)

    for (j, column) in enumerate(columns), (i, p) in enumerate(column)
        (; αθ, μθ, βT, μT) = p
        ax = Axis(
            f[i, j],
            title = L"$\mu_T = $ %$μT, $\beta_T = $ %$βT, $\mu_\theta = $ %$μθ, $\alpha_\theta = $ %$αθ",
            limits = (extrema(μs)...,  extrema(σs)...),
            xlabel = L"\mu",
            ylabel = L"\sigma",
            xlabelsize = 16,
            ylabelsize = 16,
            titlesize = 19,
        )
        inset_common = (
            width = Relative(0.2),
            height = Relative(0.2),
            halign = 0.12,
            valign = 0.84,
            xlabel = L"t",
            xlabelsize = 12,
            ylabelsize = 12,
            titlealign = :center,
            titlesize = 12,
            xticks = 0:T / 3:T,
            xticklabelsize = 10,
            yticklabelsize = 10,
        )
        ax_inset = Axis(f[i, j]; inset_common..., title = L"$\mathrm{sign}\, r_e(\tau)$",
                        yticks = [-1, 0, 1], limits = (0.0, T, -1.2, 1.2))
        for (kγ, γ) in enumerate(γs)
            pγ = (; p..., γ)
            alignment = [klrate_e_mv(T - t, mutilde(T - t, pγ), sigmatildesq(T - t, pγ), pγ) for t in tt]
            lines!(ax_inset, tt, sign.(alignment), color = Cycled(kγ))
        end

        contour!(ax, μs, σs, kldivs, labels=true, levels = exp.(-4.0:0.5:1.0), alpha=0.6)
        for (kγ, γ) in enumerate(γs)
            pγ = (; p..., γ = γ)
            lks[kγ] = lines!(ax, [mutilde(T - t, pγ) for t in tt], [sqrt(sigmatildesq(T - t, pγ)) for t in tt], color=Cycled(kγ), linewidth=3)
            vecx = ax_aspect * ( mutilde(T, pγ) - mutilde(0.96T, pγ) )
            vecy = sqrt(sigmatildesq(T, pγ)) - sqrt(sigmatildesq(0.96T, pγ))
            vecnorm = sqrt(vecx^2 + vecy^2)
            arrowangle = vecx ≈ 0.0 ? ( 1 - sign(vecy) ) * π/2 : - sign(vecx) * acos( vecy / vecnorm )
            scatter!(ax, [mutilde(0, pγ)], [sqrt(sigmatildesq(0, pγ))], color=Cycled(kγ))
            scatter!(ax, [mutilde(T, pγ)], [sqrt(sigmatildesq(T, pγ))], color=Cycled(kγ), marker=trimarker, rotation=arrowangle)
            scatter!(ax, [mutilde(T, pγ)], [sqrt(sigmatildesq(T, pγ))], color=Cycled(kγ), markersize=4)
        end
        lks[end] = lines!(ax, [μ₀ for t in tt], [sqrt(sigmasq(T - t, p)) for t in tt], linestyle = (:dash, :dense), color=:black, linewidth=3)
        scatter!(ax, μ₀, sqrt(sigmasq(0, p)), color=:black)
        scatter!(ax, μ₀, sqrt(sigmasq(T, p)), color=:black, marker=trimarker)

        muaux(γ) = mutilde(T, (; p..., γ = γ))
        sigmasqaux(γ) = sigmatildesq(T, (; p..., γ = γ))

        lines!(ax, [muaux(γ) for γ in γrange], [sqrt(sigmasqaux(γ)) for γ in γrange], color=γrange, colorrange=(0,1), colormap=:redsblues, linestyle=(:dot,:dense), linewidth=2)
    end

    Legend(titlelayout[3, 1], lks, vcat([L"$\gamma = $ %$γ" for γ in γs], L"forward process$$"), orientation = :horizontal, halign = :left, framevisible = false, labelsize = 20)
    save(joinpath(outdir, "analytic_musigma_evolution_minimal_$(diffusion_schedule).png"), f)
end

function save_bangbang_evolution(base, columns, tt, outdir)
    T = base.T
    γ_max = 5.0
    diffusion_schedule = uppercase(string(base.schd))
    f = Figure(size = (1600, 800))
    titlelayout = GridLayout(f[0, 1], halign = :left, tellwidth = false)
    Label(titlelayout[1, 1], L"Entropy evolution with $\gamma_{\max} = $ %$γ_max (%$diffusion_schedule)", halign = :left, fontsize = 28)
    Label(titlelayout[2, 1], L"Instantaneous bang-bang optimal $\gamma(t)$ vs global bang-bang optimal $\gamma(t)$", halign = :left, fontsize = 24)

    lks = Vector{Any}(undef, 4)

    for (j, column) in enumerate(columns), (i, p) in enumerate(column)
        (; αθ, μθ, βT, μT) = p
        ax = Axis(
            f[i, j],
            title = L"$\mu_T = $ %$μT, $\beta_T = $ %$βT, $\mu_\theta = $ %$μθ, $\alpha_\theta = $ %$αθ",
            limits = (0.0, T, 0.0, 0.25),
            xlabel = L"t",
            ylabel = L"KL",
            xlabelsize = 16,
            ylabelsize = 16,
            titlesize = 19,
        )

        ax_inset = Axis(
            f[i, j],
            width = Relative(0.42),
            height = Relative(0.22),
            halign = 0.88,
            valign = 0.82,
            title = L"$\gamma(t)$ schedules",
            xlabel = L"t",
            ylabel = L"\gamma",
            xlabelsize = 14,
            ylabelsize = 14,
            titlealign = :center,
            titlesize = 16,
            xticks = 0:T / 3:T,
            yticks = [0.0, γ_max],   # must be a vector, not (0.0, γ_max): Makie reads tuples as (positions, labels)
            limits = (0.0, T, -0.2γ_max, 1.2γ_max),
            xticklabelsize = 11,
            yticklabelsize = 11,
        )

        result_bb = optimal_bangbang_kl(γ_max, p)
        γfun_global_fwd = bangbang_gammafun(result_bb, :fwd)
        γfun_global_rev = bangbang_gammafun(result_bb, :rev)
        sched_inst_fwd = instantaneous_gamma_schedule(γ_max, p; direction = :fwd)
        sched_inst_rev = instantaneous_gamma_schedule(γ_max, p; direction = :rev)
        γfun_inst_fwd = sched_inst_fwd.γfun
        γfun_inst_rev = sched_inst_rev.γfun

        n_evo = length(tt)
        evo_global_fwd = kldivergence_evolution(γfun_global_fwd, p; npts = n_evo, direction = :fwd)
        evo_inst_fwd   = kldivergence_evolution(γfun_inst_fwd, p; npts = n_evo, direction = :fwd)
        evo_global_rev = kldivergence_evolution(γfun_global_rev, p; npts = n_evo, direction = :rev)
        evo_inst_rev   = kldivergence_evolution(γfun_inst_rev, p; npts = n_evo, direction = :rev)
        # τ = 0 at t = T and τ = T at t = 0, so reverse the stored KL sequence for plotting vs tt
        kl_global_fwd = reverse(evo_global_fwd.kl)
        kl_inst_fwd   = reverse(evo_inst_fwd.kl)
        kl_global_rev = reverse(evo_global_rev.kl)
        kl_inst_rev   = reverse(evo_inst_rev.kl)

        lks[1] = lines!(ax, tt, kl_global_fwd, color = GENERATED_COLOR)
        lks[2] = lines!(ax, tt, kl_inst_fwd, color = GENERATED_COLOR, linestyle = (:dash, :dense))
        lks[3] = lines!(ax, tt, kl_global_rev, color = TARGET_COLOR)
        lks[4] = lines!(ax, tt, kl_inst_rev, color = TARGET_COLOR, linestyle = (:dash, :dense))

        lines!(ax_inset, tt, t -> γfun_global_fwd(p.T - t), color = GENERATED_COLOR)
        lines!(ax_inset, tt, t -> γfun_global_rev(p.T - t), color = TARGET_COLOR)
        lines!(ax_inset, tt, t -> γfun_inst_fwd(p.T - t), color = GENERATED_COLOR, linestyle = (:dash, :dense))
        lines!(ax_inset, tt, t -> γfun_inst_rev(p.T - t), color = TARGET_COLOR, linestyle = (:dash, :dense))
    end

    Legend(titlelayout[3, 1], lks, [
        L"$H(\tilde{p}_\tau | \bar{p}_\tau)$, global bang-bang $\gamma(t)$";
        L"$H(\tilde{p}_\tau | \bar{p}_\tau)$, instantaneous $\gamma(t)$";
        L"$H(\bar{p}_\tau | \tilde{p}_\tau)$, global bang-bang $\gamma(t)$";
        L"$H(\bar{p}_\tau | \tilde{p}_\tau)$, instantaneous $\gamma(t)$"
    ], orientation = :horizontal, halign = :left, framevisible = false, labelsize = 20)
    save(joinpath(outdir, "analytic_KL_evolution_bangbang_minimal_$(diffusion_schedule).png"), f)
end

function save_multidim_kl(base, outdir)
    # This figure uses its own two groups of coordinates, as in analytic_example.jl.
    cases = ((-0.05, 6), (-0.05, 20), (0.05, 6), (0.05, 20))
    d = 4
    αθ1, μθ1, αθ2 = 1.4, -0.2, 1.1
    p1 = (; base..., αθ = αθ1, μθ = μθ1, βT = 0.1, μT = 1.0)
    T = base.T
    diffusion_schedule = uppercase(string(base.schd))
    f = Figure(size = (1600, 480))
    titlelayout = GridLayout(f[0, 1], halign = :left, tellwidth = false)
    Label(titlelayout[1, 1], L"Dependence of the final KL divergences on $\gamma$, $T = $ %$T (%$diffusion_schedule)", halign = :left, fontsize = 26)

    γrange = 0.0:0.02:5.0
    μ₀2 = 0.0
    σ₀2 = 0.2

    lks = Vector{Any}(undef, 4)

    for (j, (μθ2, n)) in enumerate(cases)
        ax = Axis(
            f[1, j],
            title = L"$\mu_\theta:$ %$μθ1, %$μθ2, $\alpha_\theta:$ %$αθ1, %$αθ2, d = %$d, n = %$n",
            limits = (first(γrange), last(γrange), -0.05, 2.0),
            xlabel = L"\gamma",
            ylabel = L"KL",
            xlabelsize = 16,
            ylabelsize = 16,
            titlesize = 16,
        )

        p2 = (; base..., μ₀ = μ₀2, σ₀ = σ₀2, αθ = αθ2, μθ = μθ2, μT = 1.0)
        βT2 = p1.βT * sqrt(sigmabarsq(0.0, p1) / sigmabarsq(0.0, p2))
        p2 = (; p2..., βT = βT2)

        kldivfun_p1(γ)    = d       * kldivergence_normals(T, T, (; p1..., γ = γ))
        kldivfun_p2(γ)    = (n - d) * kldivergence_normals(T, T, (; p2..., γ = γ))
        kldivfun(γ)       = kldivfun_p1(γ) + kldivfun_p2(γ)
        kldivrevfun_p1(γ) = d       * kldivergencerev_normals(T, T, (; p1..., γ = γ))
        kldivrevfun_p2(γ) = (n - d) * kldivergencerev_normals(T, T, (; p2..., γ = γ))
        kldivrevfun(γ)    = kldivrevfun_p1(γ) + kldivrevfun_p2(γ)

        lks[1] = lines!(ax, γrange, kldivfun,       color = :blue)
        lks[3] = lines!(ax, γrange, kldivfun_p1,    color = :blue,   linestyle = :dash)
        lks[4] = lines!(ax, γrange, kldivfun_p2,    color = :blue,   linestyle = :dot)
        lks[2] = lines!(ax, γrange, kldivrevfun,    color = :orange)
        lines!(ax, γrange, kldivrevfun_p1, color = :orange, linestyle = :dash)
        lines!(ax, γrange, kldivrevfun_p2, color = :orange, linestyle = :dot)

    end

    Legend(titlelayout[2, 1], lks, [
        L"$H(\tilde{p}_T | \bar{p}_0)$ with constant $\gamma$";
        L"$H(\bar{p}_0 | \tilde{p}_T)$ with constant $\gamma$";
        L"manifold contribution $d \cdot h'$";
        L"off-manifold contribution $(n - d) \cdot h''$"
    ], orientation = :horizontal, halign = :left, framevisible = false, labelsize = 22)
    save(joinpath(outdir, "analytic_KL_in_gamma_multidim_minimal_$(diffusion_schedule).png"), f)
end

function save_figure(schd, outdir)
    base = (; μ₀ = 0.0, σ₀ = 1.0, σ = 1.0, T = 6.0, schd)
    times = range(0.0, base.T; length = 200)
    columns = score_cases(base)
    save_kl_in_gamma(base, columns, times, outdir)
    save_musigma_evolution(base, columns, times, outdir)
    save_bangbang_evolution(base, columns, times, outdir)
    save_multidim_kl(base, outdir)
end

if abspath(PROGRAM_FILE) == @__FILE__
    outdir = mkpath(joinpath(@__DIR__, "figures2"))
    for schedule in (:edm, :ve)
        save_figure(schedule, outdir)
    end
end
