using Random
using LinearAlgebra
using SpecialFunctions

"""
    place_populations(Npop, grid_size)

Place the neurons of each population uniformly at random in a box of size `grid_size`.

# Arguments
- `Npop`: `NamedTuple` (or `Dict`) of population sizes; only entries of type `Int64` are used,
  the others are skipped.
- `grid_size`: vector with the box size in each dimension (any number of dimensions).

# Returns
- `NamedTuple` with, for each population, a `Vector` of `N` points, each point a
  `Vector{Float32}` with coordinates in `[0, grid_size[d])`, whatever the number type of `grid_size`.

# Example
```julia
using SpikingNeuralNetworks
points = SNN.place_populations((E = 80, I = 20), [1.0f0, 1.0f0])
length(points.E)   # 80
```
"""
function place_populations(Npop, grid_size)
    box = Vector{Float32}(collect(grid_size))
    Pops = Dict{Symbol,Vector}()
    for k in keys(Npop)
        !(typeof(Npop[k]) == Int64) && continue
        points = [rand(Float32, length(box)) .* box for _ = 1:Npop[k]]
        Pops[k] = points
    end
    return Pops |> dict2ntuple
end

@doc raw"""
    periodic_distance(x1::Real, x2::Real, grid_size::Real)
    periodic_distance(point1::Vector{Float32}, point2::Vector{Float32}, grid_size::Real)
    periodic_distance(point1::Vector{Float32}, point2::Vector{Float32}, grid_size::Vector)

Distance on a torus (periodic boundary conditions).

- Scalars: ``d = \min(|x_1 - x_2|,\ L - |x_1 - x_2|)``.
- Points with a scalar `grid_size` ``L`` (same size in every dimension): Euclidean periodic
  distance ``\sqrt{\sum_n d_n^2}``.
- Points with a vector `grid_size` ``(L_1, L_2, \dots)``: Euclidean periodic distance
  ``\sqrt{\sum_n d_n^2}`` with ``d_n`` computed with ``L_n``.

# Example
```julia
using SpikingNeuralNetworks
SNN.periodic_distance([0.05f0, 0.0f0], [0.95f0, 0.0f0], 1.0f0)   # 0.1
```
"""
function periodic_distance(point1::Real, point2::Real, grid_size::Real)
    abs(min(abs(point1 - point2), grid_size - abs(point1 - point2)))
end
function periodic_distance(
    point1::Vector{Float32},
    point2::Vector{Float32},
    grid_size::Vector{T},
) where {T<:Real}
    return sqrt(
        sum(
            map(eachindex(point1)) do n
                min(abs(point1[n] - point2[n]), grid_size[n] - abs(point1[n] - point2[n]))^2
            end,
        ),
    )
end
function periodic_distance(
    point1::Vector{Float32},
    point2::Vector{Float32},
    grid_size::T,
) where {T<:Real}
    return sqrt(
        sum([
            periodic_distance(point1[n], point2[n], grid_size)^2 for n in eachindex(point1)
        ]),
    )
end

"""
    neurons_within_circle(points, center, distance, grid_size)

Boolean mask of the neurons whose `periodic_distance` from `center` is `<= distance`.

# Arguments
- `points::Vector{Vector{Float32}}`: The coordinates of the neurons.
- `center::Vector{Float32}`: The coordinates of the center point.
- `distance`: The maximum distance from the center point.
- `grid_size`: The size of the grid (scalar or vector, see `periodic_distance`).

# Returns
- `Vector{Bool}` with one entry per point (use `findall` to get indices).
"""
function neurons_within_circle(points, center, distance, grid_size)
    map(x->periodic_distance(x, center, grid_size) <= distance, points)
end

function neurons_within(func::Function, kwargs...) end

"""
    neurons_outside_area(points, center, distance, grid_size)

Find the indices of neurons outside a specified area around a center point.

# Arguments
- `points::Vector{Vector{Float32}}`: The coordinates of the neurons.
- `center::Vector{Float32}`: The coordinates of the center point.
- `distance`: The minimum distance from the center point.
- `grid_size`: The size of the grid (scalar or vector, see `periodic_distance`).

# Returns
- `Vector{Int}`: indices of the neurons with `periodic_distance > distance`.
"""
function neurons_outside_area(points, center, distance, grid_size)
    return [
        i for
        i = 1:length(points) if periodic_distance(points[i], center, grid_size) > distance
    ]
end


@doc raw"""
    gaussian_weight(pre::Vector{Float32}, post::Vector{Float32} = [0, 0]; σx, σy, grid_size::Vector{Float32})

Gaussian profile ``\exp(-(d_x/\sigma_x)^2 - (d_y/\sigma_y)^2)`` of the periodic distances
``d_x, d_y`` between two 2D points (computed with `exp64`; note there is no factor 1/2 in the
exponent).
# Arguments
- `pre::Vector{Float32}`: The coordinates of the pre-synaptic neuron.
- `post::Vector{Float32}`: The coordinates of the post-synaptic neuron.
- `σx::Float32`: The standard deviation of the Gaussian in the x-direction.
- `σy::Float32`: The standard deviation of the Gaussian in the y-direction.
- `grid_size::Vector{Float32}`: The size of the grid.

# Returns
- `weight::Float32`: The Gaussian weight between the pre- and post-synaptic neurons.
"""
function gaussian_weight(
    pre::Vector{Float32},
    post::Vector{Float32} = [0.0f0, 0.0f0];
    σx::Float32,
    σy::Float32,
    grid_size::Vector{Float32},
)
    begin
        x = periodic_distance(post[1], pre[1], grid_size[1])
        y = periodic_distance(post[2], pre[2], grid_size[2])
        return exp64(-(x/σx)^2 - (y/σy)^2)
    end
end


@doc raw"""
    compute_connections(pre::Symbol, post::Symbol, points; conn::NamedTuple, spatial::NamedTuple, dist::Sampleable)

Draw a distance-dependent connectivity from the population `pre` to `post` on a 2D torus, with a mean connection probability of
``\epsilon p``, ``p`` = `conn.p`.

`points` is the output of `place_populations`; `points.pre` and `points.post` are used.
Connection weights are drawn from the distribution `dist`. Periodic distances are computed
with `periodic_distance`. `spatial.grid_size` is the size ``(L_x, L_y)`` of the box, in numbers of any type. Every pair is connected independently,
with a probability ``P_{ij}`` that depends on the distance. Pairs with `i == j` are excluded when `pre == post` (``P_{ii} = 0``). Two rules are
available, selected by `spatial.type`:

- `:gaussian` (fields `σs`, `grid_size`, `ϵ`): ``(\sigma_x, \sigma_y)`` = `spatial.σs[pre]` and
```math
P_{ij} = \min(1,\ \gamma\,\epsilon\,p\,g_{ij}),
```
  with ``g_{ij}`` = `gaussian_weight(pre_j, post_i)` and ``\gamma`` such that the mean of ``P`` over the box is ``\epsilon p``. While
  ``\gamma\,\epsilon\,p \le 1``, ``\gamma`` is the inverse of the mean of ``g``, about ``L_x L_y / (\pi \sigma_x \sigma_y)`` for a profile narrower than the box. For a
  larger ``\epsilon p`` the top of the profile is flat at probability 1 and ``\gamma`` is larger (found by bisection): the density is kept, the
  profile is wider than ``\sigma``, and a warning gives the fraction of pairs with probability 1. The mean is taken on a grid of at least 200 x 200 points.
- `:critical_distance` (fields `dc`, `ϵ`, `grid_size`, `p_long`): with ``A = L_x L_y``, ``a`` the area closer than ``d_c`` to a point
  (``\pi d_c^2`` if ``d_c`` is at most half of the shorter side), and the fraction ``p_l = `` `spatial.p_long[pre]` of long-range connections, a pair closer than
  ``d_c`` is connected with probability ``p_{short} = (1 - p_l)\,\epsilon\,p\,A / a`` and a farther pair with ``p_{long} = p_l\,\epsilon\,p\,A / (A - a)``.

An `ArgumentError` is thrown for another `spatial.type`, and if the mean probability cannot be reached: ``\epsilon p > 1``; for `:gaussian`, ``\epsilon p`` larger than the fraction of the box
where the profile is not 0 (`gaussian_weight` is 0 for ``(d_x/\sigma_x)^2 + (d_y/\sigma_y)^2 > 10``), or ``\sigma`` below 1/2000 of the box; for `:critical_distance`,
``p_{short}`` or ``p_{long}`` above 1 (the message gives the largest possible `p`).

# Returns
- `L::BitMatrix` (`N_post x N_pre`): connection mask.
- `W::Matrix{Float32}`: weights (`rand(dist)` where `L` is true, 0 elsewhere).
- `P::Matrix{Float32}`: the connection probabilities used for the draw.

# Example
```julia
using SpikingNeuralNetworks, Distributions
points = SNN.place_populations((E = 100,), [1.0f0, 1.0f0])
spatial = (type = :gaussian, σs = (E = (0.2f0, 0.2f0),), grid_size = [1.0f0, 1.0f0], ϵ = 1.0f0)
L, W, P = SNN.compute_connections(:E, :E, points; conn = (p = 0.1,), spatial, dist = Normal(1, 0.1))
```
"""
function compute_connections(pre::Symbol, post::Symbol, points; conn::NamedTuple, spatial::NamedTuple, dist::Sampleable)
    @assert length(spatial.grid_size) == 2 "grid_size must be a vector of length 2"
    box = Vector{Float32}(collect(spatial.grid_size))
    pre_points = Vector{Float32}[p for p in getfield(points, pre)]
    post_points = Vector{Float32}[p for p in getfield(points, post)]

    label = "compute_connections $pre => $post"
    density = _connection_density(label, conn.p, spatial.ϵ)
    if spatial.type == :gaussian
        σx, σy = Float32.(getfield(spatial.σs, pre))
        P = _gaussian_probabilities(label, density, pre_points, post_points, box, σx, σy)
        pre == post && (P[diagind(P)] .= 0)
        _warn_flat_profile(label, conn.p, spatial.ϵ, (σx, σy), P)
    elseif spatial.type == :critical_distance
        p_l = getfield(spatial.p_long, pre)
        P = _critical_distance_probabilities(label, density, spatial.ϵ, pre_points, post_points, box, spatial.dc, p_l)
        pre == post && (P[diagind(P)] .= 0)
    else
        throw(ArgumentError("$label: unknown spatial.type $(repr(spatial.type)), use :gaussian or :critical_distance"))
    end

    L, W = _draw_connections(P, dist)
    return L, W, P
end

# mean connection probability ϵ p
function _connection_density(label, p, ϵ)
    density = Float64(ϵ) * Float64(p)
    0 <= density <= 1 || throw(ArgumentError("$label: the mean connection probability ϵ p must be between 0 and 1, got ϵ = $ϵ, p = $p"))
    return density
end

# One draw per pair, column by column, and one weight per connection.
function _draw_connections(P::Matrix{Float32}, dist)
    L = falses(size(P))
    W = zeros(Float32, size(P))
    for pair in eachindex(P)
        if rand() < P[pair]
            L[pair] = true
            W[pair] = rand(dist)
        end
    end
    return L, W
end

# ---- Gaussian profile

function _gaussian_probabilities(label, density::Float64, pre_points, post_points, box::Vector{Float32}, σx::Float32, σy::Float32)
    profile(pre, post) = gaussian_weight(pre, post; σx, σy, grid_size = box)
    peak = Float32(_peak_probability(label, density, _profile_on_grid(label, box, σx, σy)))
    return Float32[min(1.0f0, peak * profile(a, b)) for b in post_points, a in pre_points]
end

# Values of the profile around one neuron on a regular grid of the box. The box is periodic: its two edges are the same place, and only one is
# in the grid. The spacing is at most σ, where the mean over the grid differs from the integral by less than 0.1 %.
function _profile_on_grid(label, box::Vector{Float32}, σx::Float32, σy::Float32)
    σx > 0 && σy > 0 || throw(ArgumentError("$label: σ must be positive, got ($σx, $σy)"))
    nx, ny = (max(200.0, ceil(Float64(L) / σ)) for (L, σ) in zip(box, (σx, σy)))
    max(nx, ny) <= 2000 || throw(ArgumentError(
        "$label: σ = ($σx, $σy) is less than 1/2000 of the box $box, the profile vanishes nearly everywhere"))
    xs, ys = (Float32[(k / n - 0.5) * L for k in 0:Int(n)-1] for (L, n) in zip(box, (nx, ny)))
    return [Float64(gaussian_weight([x, y]; σx, σy, grid_size = box)) for x in xs for y in ys]
end

# Factor c such that the mean of min(1, c g) over the values `g` of the profile (at most 1) is `density`.
function _peak_probability(label, density::Float64, g::Vector{Float64})
    density == 0 && return 0.0
    c = density / mean(g)
    c <= 1 && return c

    # The top of the profile is at probability 1. The mean grows with c, up to the fraction of the grid where the profile is not 0.
    reachable = count(>(0), g) / length(g)
    density <= reachable || throw(ArgumentError(
        "$label: a mean connection probability ϵ p = $(round(density, digits = 4)) cannot be reached. The Gaussian profile is 0 at more than " *
        "sqrt(10) σ from a neuron, so ϵ p is at most $(round(reachable, digits = 4)) in this box. Use a larger σ or a smaller ϵ p."))
    lower, upper = c, 1 / minimum(filter(>(0), g))
    while upper - lower > 1e-7 * upper
        middle = (lower + upper) / 2
        mean(x -> min(1.0, middle * x), g) < density ? (lower = middle) : (upper = middle)
    end
    return upper
end

function _warn_flat_profile(label, p, ϵ, σ, P)
    n = count(==(1), P)
    n == 0 && return nothing
    @warn "$label: p = $p, ϵ = $ϵ and σ = $σ give a peak probability above 1. The Gaussian profile is cut at 1 and scaled to keep the mean " *
        "probability ϵ p: $(round(100 * n / length(P), digits = 1)) % of the pairs have probability 1 and the profile is wider than σ." maxlog = 1 _id = Symbol(label, p, ϵ, σ)
    return nothing
end

# ---- Critical distance

function _critical_distance_probabilities(label, density::Float64, ϵ, pre_points, post_points, box::Vector{Float32}, dc, p_l)
    0 <= p_l <= 1 || throw(ArgumentError("$label: the fraction of long-range connections p_long must be between 0 and 1, got $p_l"))
    area = Float64(box[1]) * Float64(box[2])
    near = _periodic_disc_area(Float64(dc), Float64(box[1]), Float64(box[2]))
    far = area - near

    # probability of a pair divided by ϵ p (0 if there are no such connections)
    short = p_l == 1 ? 0.0 : (1 - p_l) * area / near
    long = p_l == 0 ? 0.0 : p_l * area / far
    if density * max(short, long) > 1
        throw(ArgumentError(
            "$label: ϵ p = $(round(density, digits = 4)) needs a probability of $(round(density * short, digits = 3)) for the pairs closer than dc = $dc and " *
            "$(round(density * long, digits = 3)) for the others. With ϵ = $ϵ and p_long = $p_l, p is at most $(round(1 / (ϵ * max(short, long)), digits = 3))."))
    end
    p_short, p_long = Float32(density * short), Float32(density * long)
    return Float32[periodic_distance(b, a, box) < dc ? p_short : p_long for b in post_points, a in pre_points]
end

# Area of the points closer than `r` to a given one on a torus of sides `X`, `Y`: that of a disc cut by the rectangle of sides `X`, `Y` around it.
function _periodic_disc_area(r::Float64, X::Float64, Y::Float64)
    r <= min(X, Y) / 2 && return π * r^2
    r >= hypot(X, Y) / 2 && return X * Y
    # a quarter of the disc: the integral over x of min(Y / 2, sqrt(r^2 - x^2))
    primitive(x) = (x * sqrt(r^2 - x^2) + r^2 * asin(x / r)) / 2
    x_cut = r > Y / 2 ? sqrt(r^2 - (Y / 2)^2) : 0.0
    x_end = min(X / 2, r)
    return 4 * (x_cut * Y / 2 + primitive(x_end) - primitive(x_cut))
end

@doc raw"""
    linear_network(N; σ_w = 0.38, w_max = 2.0, kwargs...)

Weight matrix of a ring network: `N` neurons at angles ``\theta_i = 2\pi i / N`` with
```math
W_{ij} = w_0 + (w_{max} - w_0)\,\exp\!\left(-\frac{d(\theta_i, \theta_j)^2}{2\sigma_w^2}\right),
\qquad d = \min(|\theta_i - \theta_j|,\ 2\pi - |\theta_i - \theta_j|),
```
where the baseline
``w_0 = w_{max}\,\sigma_w\,(\mathrm{erf}(\pi/(\sqrt{2}\sigma_w)) - \sqrt{2\pi}) /
(\sigma_w\,\mathrm{erf}(\pi/(\sqrt{2}\sigma_w)) - \sqrt{2\pi})`` is computed by the function.
The diagonal is set to zero. `kwargs` are ignored.

Reference not given in the code.

# Returns
- `W::Matrix{Float64}` (`N x N`).
"""
function linear_network(N; σ_w = 0.38, w_max = 2.0, kwargs...)
    # Function to calculate wθ^sE
    function wθ_sE(θ_j, θ_i, w_0, w_, σ_w)
        return w_0 +
               (w_ - w_0) * exp(-(min(abs(θ_j - θ_i), 2π - abs(θ_j - θ_i)))^2 / (2 * σ_w^2))
    end

    # Function to calculate w_0
    function w_0(w, σ_w)
        return w * σ_w * (erf(π / (sqrt(2) * σ_w)) - sqrt(2π)) /
               (σ_w * erf(π / (sqrt(2) * σ_w)) - sqrt(2π))
    end

    w_norm = w_0(w_max, σ_w)

    neuron_position = [i * 2π / N for i = 1:N]
    W = zeros(N, N)
    for i = 1:N
        for j = 1:N
            W[i, j] = wθ_sE(neuron_position[i], neuron_position[j], w_norm, w_max, σ_w)
            W[j, j] = 0.0f0
        end
    end
    return W
end

"""
    spatial_activity(points, activity; T, L = nothing, N = nothing, grid_size = (x = [0, 0.1], y = [0, 0.1]))

Average `activity` over the cells of a regular 2D grid and over time windows.

# Arguments
- `points`: tuple `(xs, ys)` of the neuron coordinates.
- `activity::Matrix`: `N_neurons x N_timepoints`.
- `T`: time windows. A number `T` gives the windows `(1+(t-1)T):(tT)` for
  `t = 1:(N_timepoints ÷ T)`; a vector gives the windows explicitly (each element a range of
  column indices).
- `L` or `N` (exactly one must be given): cell side (number, or `(x = Lx, y = Ly)`), or number of
  cells per dimension (number, or `(x = Nx, y = Ny)`).
- `grid_size = (x = [x0, x1], y = [y0, y1])`: extent of the grid.

# Returns
- `spatial_avg::Array{Any,3}`: `nx x ny x n_windows`, mean activity of the neurons in each cell
  and window (0 for empty cells). A cell contains its lower edges; the last one also contains the upper edge of the grid.
- `x_range`, `y_range`: ranges spanning `grid_size.x` and `grid_size.y` with
  `max(nx, 2)` and `max(ny, 2)` points.

# Example
```julia
using SpikingNeuralNetworks
xs = [0.05, 0.15, 0.25, 0.35]
ys = [0.05, 0.15, 0.25, 0.35]
activity = rand(4, 100)          # 4 neurons, 100 time points
avg, xr, yr = SNN.spatial_activity((xs, ys), activity; T = 10, L = 0.1,
                                   grid_size = (x = [0, 0.4], y = [0, 0.4]))
size(avg)   # (4, 4, 10)
```
"""
function spatial_activity(points, activity; T, L=nothing, N=nothing, grid_size = (x = [0, 0.1], y = [0, 0.1]))
    @assert isnothing(L) && !isnothing(N) || !isnothing(L) && isnothing(N) "Either L or N must be provided, but not both."

    xs, ys = points
    _, num_values = size(activity)

    time_indices = Vector{}()
    if isa(T, Number)
        for t = 1:(num_values÷T)
            push!(time_indices, (1+(t-1)*T):(t*T))
        end
    elseif isa(T, AbstractVector)
        for t in eachindex(T)
            push!(time_indices, T[t])
        end
    else
        error("T is: $(typeof(T)). It must be a number or a vector of time_indices")
    end

    if isnothing(L)
        Nx, Ny = isa(N, Number) ? (N, N) : (N.x, N.y)
        Lx = (grid_size.x[2] - grid_size.x[1]) / Nx
        Ly = (grid_size.y[2] - grid_size.y[1]) / Ny
        n_cells_x, n_cells_y = Nx, Ny
    else
        Lx, Ly = isa(L, Number) ? (L, L) : (L.x, L.y)
        # cells that cover the grid; a length that divides it up to rounding gives no extra cell
        n_cells(extent, len) = ceil(Int, extent / len - 1e-6)
        n_cells_x = n_cells(grid_size.x[2] - grid_size.x[1], Lx)
        n_cells_y = n_cells(grid_size.y[2] - grid_size.y[1], Ly)
    end

    # Define the grid size
    @unpack x, y = grid_size
    x_range, y_range = n_cells_x, n_cells_y
    in_cell(position, k, n, len, edges) =
        (k - 1) * len <= position - edges[1] && (position - edges[1] < k * len || (k == n && position <= edges[2]))

    spatial_avg = Array{Any,3}(undef, x_range, y_range, length(time_indices))
    spatial_avg[:].=0
    for t in eachindex(time_indices)
        interval = time_indices[t]
        for j = 1:x_range
            for k = 1:y_range
                # Find points within the current grid cell
                indices_x = findall(_x -> in_cell(_x, j, n_cells_x, Lx, x), xs) |> Set
                indices_y = findall(_y -> in_cell(_y, k, n_cells_y, Ly, y), ys) |> Set
                indices = intersect(indices_x, indices_y) |> collect
                isempty(indices) && continue
                spatial_avg[j, k, t] = mean(activity[indices, interval])
            end
        end
    end
    x_range = range(x[1], stop = x[end], length = maximum([x_range, 2]))
    y_range = range(y[1], stop = y[end], length = maximum([y_range, 2]))
    return spatial_avg, x_range, y_range
end

export place_populations,
    periodic_distance,
    compute_connections,
    neurons_within_circle,
    neurons_outside_area,
    linear_network,
    spatial_activity
