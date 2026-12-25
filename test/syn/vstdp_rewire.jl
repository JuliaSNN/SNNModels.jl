# Event-driven vSTDP after a change of the number of synapses: the snapshots of the deferred potentiation follow the storage.
using SNNModels
using Test
@load_units

@testset "vSTDPParameter after update_sparse_matrix!: $what" for (what, before, after) in
        (("synapses added", (i, j) -> i == j, (i, j) -> true), ("synapses removed", (i, j) -> true, (i, j) -> i == j))
    N = 60
    matrix_of(f) = SNNModels.sparse(Float32[f(i, j) for i in 1:N, j in 1:N])
    rule(P) = P(A_LTD = 0.0, A_LTP = 1e-2, θ_LTP = -55.0)
    function build(P)
        pre, post = Identity(N = N), Identity(N = N)
        syn = SpikingSynapse(pre, post, :g; conn = matrix_of(before), LTPParam = rule(P))
        syn.v_post = fill(-50.0f0, N)
        return pre, syn, compose(; pre, post, syn, silent = true)
    end
    function run!(P)
        pre, syn, model = build(P)
        pre.g .= 1
        train!(; model, duration = 1ms)
        old = copy(plasticity_value(syn, :W))
        @test all(>(1), old)
        update_sparse_matrix!(syn, matrix_of(after))
        @test plasticity_value(syn, :W) == ones(Float32, length(syn.W))     # read before any step
        SNNModels.sync_weights!(syn)
        @test syn.W == ones(Float32, length(syn.W))
        # rewired twice between two steps
        update_sparse_matrix!(syn, matrix_of(before))
        update_sparse_matrix!(syn, matrix_of(after))
        train!(; model, duration = 5ms)
        return copy(plasticity_value(syn, :W))
    end
    event, dense = run!(vSTDPParameter), run!(vSTDPDenseParameter)
    @test event ≈ dense rtol = 1e-5
    @test all(>(1), event)
end
