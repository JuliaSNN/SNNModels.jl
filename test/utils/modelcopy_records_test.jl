#=
Copies of models with records
=============================

Purpose: `modelcopy`, and `perturbation_test` which uses it, work for every kind of record: the copy starts with empty buffers of the right
type and records again.

Inputs: small populations with dense records, lists of snapshots (integer variables, `Float64` populations) and spikes.
Outputs: test results.
=#
using SNNModels
using Test
@load_units

@testset "modelcopy and perturbation_test with lists of snapshots: $FT" for FT in (Float32, Float64)
    E = IF(N = 3, VFT = Vector{FT}, param = IFParameter(; FT, El = -45mV), synapse = DoubleExpSynapse(; FT), spike = PostSpike(; FT), name = "E")
    monitor!(E, [:v, :tabs, :fire]; sr = 1kHz)
    model = compose(; E, silent = true, time = Time{FT}())
    sim!(model, 100.0)
    samples = copy(getvariable(E, :v))

    copied = modelcopy(model).pop.E
    for key in (:v, :tabs)
        dense = E.records[:meta][:mode][key] === :dense
        @test dense == (FT == Float32 && key == :v)
        @test isempty(copied.records[key])
        dense || @test typeof(copied.records[key]) == typeof(E.records[key])
    end
    @test all(iszero, values(copied.records[:meta][:allocated]))
    @test getvariable(E, :v) == samples                                        # the original is untouched

    perturbed = perturbation_test(model, 20.0; train = false).pop.E
    @test size(getvariable(perturbed, :v)) == (3, 20) && size(getvariable(perturbed, :tabs)) == (3, 20)
    @test eltype(getvariable(perturbed, :v)) == FT

    # the windows are stored in the original, in Float32
    perturbation_test(model, 20.0; train = false, add_records = "same")
    sim!(model, 20.0)
    for key in (:v, :tabs)
        window = only(perturbation_windows(E, key, "same"))
        @test (window.tstart, window.tend) == (101, 120)
        @test window.data == Float32.(getvariable(E, key)[:, end-19:end])
    end
end
