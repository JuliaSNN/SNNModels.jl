#=
Neurons of the partitions: lists of neurons, merge of the partitions in the order of the population, and the lists for which the rounding is that of
the serial run.

Inputs    random assignments, sorted runs and states of neurons.
Outputs   tests of `src/partition/neurons.jl` and `merging.jl`. For the rounding: the condition holds, and outside it a difference is seen.
=#
@isdefined(test_exact) || include("helpers.jl")

lists_of(owners, nparts) = PSM._neurons_of_partitions(owners, nparts, IF(; N = length(owners), name = "E"))

# ---- lists ----------------------------------------------------------------------------------------------------------------------

@testset "lists of an assignment: $kind" for (kind, owners_of) in pairs(OWNERS)
    for (N, nparts) in ((300, 2), (300, 8), (75, 3), (9, 9))
        owners = owners_of(N, nparts)
        lists = lists_of(owners, nparts)
        @test all(p -> lists[p] == findall(==(p), owners), 1:nparts)                    # ascending, as numbers of the population
        for (p, list) in enumerate(lists)
            @test all(i -> (i in list) == (owners[i] == p), 1:N) && !(0 in list) && !(N + 1 in list)
            @test [PSM._local_index(list, i) for i in list] == 1:length(list)
        end
    end
end

@testset "form of the lists" begin
    # contiguous neurons are a range, whatever the order of the partitions; only partitions in ascending order need no merge
    lists = lists_of(contiguous_owners([100, 150, 50]), 3)
    @test lists == [1:100, 101:250, 251:300] && all(r -> r isa UnitRange, lists) && PSM._in_order(lists)
    lists = lists_of(descending_owners(300, 3), 3)
    @test lists == [201:300, 101:200, 1:100] && all(r -> r isa UnitRange, lists) && !PSM._in_order(lists)
    @test PSM._in_order(lists_of(fill(1, 20), 1))

    # one partition contiguous, the others not; the maps are stored once
    owners = vcat(fill(2, 50), repeat([1, 3], 50))
    lists = lists_of(owners, 3)
    @test lists[2] === 1:50 && lists[1] isa PSM.ScatteredNeurons && lists[1].map === lists[3].map && !PSM._in_order(lists)
    owners[51] = 3                                                                       # the vector of the user is copied
    @test 51 in lists[1]

    # a neuron is found without a search
    question(r, i) = i in r ? PSM._local_index(r, i) : 0
    question(lists[1], 60)
    @test (@allocated question(lists[1], 61)) == 0
end

# ---- merge ----------------------------------------------------------------------------------------------------------------------

@testset "merge of ascending runs" begin
    rng = Xoshiro(2)
    for nruns in 1:9, total in (0, 1, 5, 200), start in (1, 4)
        # runs of random lengths, some of them empty
        ends = sort(rand(rng, 0:total, nruns))
        ends[end] = total
        entries = randperm(rng, 1000)[1:total]
        runs = [sort(entries[((k == 1 ? 0 : ends[k-1])+1):ends[k]]) for k in 1:nruns]
        before = Int32[7, 9, 8][1:start-1]                                               # entries before `start` are not touched
        list = vcat(before, Int32.(reduce(vcat, runs)))
        PSM._merge_runs!(list, similar(list, total), start, ends .+ (start - 1), nruns)
        @test list == vcat(before, sort(entries))
    end
end

# ---- rounding -------------------------------------------------------------------------------------------------------------------

@testset "contiguous slices: multiples of 16 neurons, at least 32" begin
    # the condition for lists of any kind is the condition on the bounds of contiguous slices that cover the population
    for N in (31, 64, 75, 96, 100, 256, 300, 1000), nparts in 2:min(8, N), align in (1, 3, 8, 16, 32)
        slices = PSM._slices(N, nparts, align)
        by_bounds = all(r -> (first(r) - 1) % 16 == 0 && length(r) >= 32, slices)
        @test all(r -> PSM._is_exact_slice(r, N), slices) == by_bounds
    end
    @test all(r -> PSM._is_exact_slice(r, 300), lists_of(random_exact_owners(300, 8), 8))
    @test !all(r -> PSM._is_exact_slice(r, 300), lists_of(random_owners(300, 2), 2))
    @test all(r -> PSM._is_exact_slice(r, 256), lists_of(descending_owners(256, 4), 4))
    @test !any(r -> PSM._is_exact_slice(r, 256), lists_of(interleaved_owners(256, 16), 16))        # 16 neurons each
end

# Two lists in groups of 4 neurons, for which 16 or 8 neurons per vector may or may not give the same remainder as in the whole population.
function grouped_owners(rng)
    N = 4rand(rng, 16:80)
    ngroups, in_tail = N ÷ 4, (N % 16) ÷ 4
    tail = rand(rng, 1:2, in_tail)                                  # partition of each group beyond the last multiple of 16
    blocks = shuffle(rng, repeat(mod1.(1:(ngroups-in_tail)÷4, 2); inner = 4))
    return vcat(shuffle(rng, repeat(blocks; inner = 4)), repeat(tail; inner = 4))
end
same_remainder(r, N, width) = count(>(N - N % width), r) == length(r) % width

@testset "the remainder is compared for every vector width" begin
    rng = Xoshiro(6)
    accepted = widths_differ = 0
    for _ in 1:500
        owners = grouped_owners(rng)
        N, lists = length(owners), lists_of(owners, 2)
        @test all(r -> same_remainder(r, N, 16), lists)
        for r in lists
            expected = length(r) >= 32 && all(width -> same_remainder(r, N, width), (2, 4, 8, 16))
            @test PSM._is_exact_slice(r, N) == expected
            accepted += expected
            widths_differ += length(r) >= 32 && !expected
        end
    end
    @test accepted > 50 && widths_differ > 50                       # both cases are reached
end

# Kernels that round a neuron according to its position. Each function gives the state of the neurons `list` after some steps on their own
# input: `values` has one row per neuron.
function filtered_receptors(synapse, values, list)
    p = IF(; N = length(list), synapse)
    p.synvars.ge .= values[list, 1]
    p.synvars.gi .= values[list, 2]
    for k in 1:3
        p.receptors.glu .= values[list, 2k+1]
        p.receptors.gaba .= values[list, 2k+2]
        integrate!(p, p.param, PDT)
    end
    return hcat(p.synvars.ge, p.synvars.gi)
end
function filtered_potential(rule, values, list)
    pre, post = Identity(N = 10), IF(; N = length(list))
    c = SpikingSynapse(pre, post, :ge; conn = PSM.sparse(ones(Float32, length(list), 10)), LTPParam = rule)
    T = Time()
    for step in 1:100
        PSM.update_time!(T, PDT)
        post.v .= -70 .+ 5 .* values[list, 1+step%8]
        PSM.plasticity!(c, c.param, PDT, T)
    end
    return hcat(c.LTPVars.u, c.LTPVars.v)
end
const POSITION_KERNELS = (
    "SingleExpSynapse" => (values, list) -> filtered_receptors(SingleExpSynapse(), values, list),
    "CurrentSynapse" => (values, list) -> filtered_receptors(CurrentSynapse(), values, list),
    "vSTDP" => (values, list) -> filtered_potential(vSTDPParameter(), values, list),
    "vSTDP, delayed potential" => (values, list) -> filtered_potential(vSTDPParameter(delay_uv = 0.7f0), values, list),
)

@testset "rounding of a neuron and its place in the slice: $name" for (name, kernel) in POSITION_KERNELS
    rng = Xoshiro(4)
    # neurons that differ between the whole population and lists for `owners`, over several random states
    function differing(N, owners_of, nparts)
        return sum(1:20) do _
            values = 5 .* rand(rng, Float32, N, 8)
            whole = kernel(values, 1:N)
            lists = lists_of(owners_of(N, nparts), nparts)
            count(stacked([kernel(values, list) for list in lists], lists) .!= whole)
        end
    end

    # lists that fulfil the condition: the same bits
    for (N, nparts) in ((640, 2), (640, 5), (300, 3), (300, 8), (331, 4), (64, 2))
        @test (N, nparts, differing(N, random_exact_owners, nparts)) == (N, nparts, 0)
    end
    # any lists that the condition accepts, among some that it does not
    accepted = 0
    for _ in 1:300
        owners = grouped_owners(rng)
        all(r -> PSM._is_exact_slice(r, length(owners)), lists_of(owners, 2)) || continue
        accepted += 1
        @test differing(length(owners), (N, nparts) -> owners, 2) == 0
    end
    @test accepted > 30
    @test differing(640, interleaved_owners, 4) == 0
    @test differing(640, descending_owners, 4) == 0

    # Control: other lists, of which the runner warns. The kernels round all neurons alike on some processors, and if the bounds are checked
    # (the loops are not vectorised then): neurons with the same values show it.
    equal_neurons = [kernel(repeat(5 .* rand(rng, Float32, 1, 8), 331), 1:331) for _ in 1:200]
    if all(x -> allequal(eachrow(x)), equal_neurons)
        @info "every neuron is rounded alike on this processor with these options: no control" name
        @test_skip name
    else
        outside(N, nparts) = vcat(shuffle(rng, mod1.(1:N-nparts*13, nparts)), repeat(1:nparts, 13))
        @test differing(331, outside, 3) > 0
    end
end
