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

function save_figure(schd, outdir)
    base = (; μ₀ = 0.0, σ₀ = 1.0, σ = 1.0, μT = 1.0, T = 6.0, schd)
    times = range(0, base.T; length = 200)
    γrange = 0.0:0.1:5.0
    schedule = uppercase(string(schd))
    fig = Figure(size = (1600, 1110))
    Label(fig[-1, 1:4], "Dependence on the final KL divergences on γ and score error, T=6 ($schedule)";
          fontsize = 28)

    # KL panels, listed by column from the left.
    columns = (
        (αθ = 0.9, upper = (μθ = -0.4, βT = 0.2), lower = (μθ = -0.4, βT = 1.2)),
        (αθ = 1.1, upper = (μθ =  0.4, βT = 1.4), lower = (μθ = -0.4, βT = 1.2)),
        (αθ = 1.1, upper = (μθ =  0.4, βT = 0.1), lower = (μθ = -0.4, βT = 0.2)),
        (αθ = 1.3, upper = (μθ =  0.4, βT = 0.6), lower = (μθ = -0.4, βT = 1.2)),
    )
    mse_axes = Axis[]
    for (j, column) in enumerate(columns)
        common = (; base..., column.αθ)
        upper = (; common..., column.upper...)
        lower = (; common..., column.lower...)

        # The prior does not enter Eq. (42). Equal αθ and equal |μθ - μ₀| give
        # identical coefficients of 1/σ(t)^2 and 1/σ(t)^4 in both rows.
        shared_mse = [score_error_mse(t, lower) for t in times]
        @assert all(isapprox(score_error_mse(t, upper), mse) for (t, mse) in zip(times, shared_mse))
        curves = plot_kl!(fig[1, j], upper, γrange, times)
        plot_kl!(fig[2, j], lower, γrange, times)
        ax = Axis(fig[3, j]; xlabel = L"t", ylabel = L"\mathbb{E}_{p_t}[\epsilon_t^2]",
                  title = L"Score MSE ($\alpha = %$(column.αθ)$)", titlesize = 19,
                  limits = (0, base.T, 0, nothing), xticks = 0:2:base.T,
                  xlabelsize = 16, ylabelsize = 16)
        push!(mse_axes, ax)
        lines!(ax, times, shared_mse; color = :black, linewidth = 2)
        if j == 1
            Legend(fig[0, 1:4], curves, [
                L"$H(\tilde{p}_T | p_0)$ with constant $\gamma$",
                L"$H(p_0 | \tilde{p}_T)$ with constant $\gamma$",
                L"$H(\tilde{p}_T | p_0)$ with optimal bang-bang $\gamma(t)$",
                L"$H(p_0 | \tilde{p}_T)$ with optimal bang-bang $\gamma(t)$",
            ]; orientation = :horizontal, framevisible = false, labelsize = 20)
        end
    end
    linkyaxes!(mse_axes...)
    rowsize!(fig.layout, 3, Relative(0.24))
    save(joinpath(outdir, "analytic_KL_in_gamma_minimal_$(schedule).png"), fig)
end

if abspath(PROGRAM_FILE) == @__FILE__
    outdir = mkpath(joinpath(@__DIR__, "figures2"))
    for schedule in (:edm, :ve)
        save_figure(schedule, outdir)
    end
end
