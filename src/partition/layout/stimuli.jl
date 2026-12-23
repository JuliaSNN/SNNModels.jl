#=
Layouts of the stimuli of the library: whose random numbers they draw.

Inputs    a stimulus with its parameter.
Outputs   methods of `partition_layout`, of which the runner reads `draws` only: a stimulus is not cut field by field, its form in a partition is
          built by `_slice_stimulus`.

The pair of types is declared: a parameter type of the user may have its own `stimulate!`, with draws that are not known here. The runner refuses
a stimulus whose draws are `nothing`. A stimulus that draws nothing and runs in the same way in every partition is `CommonDraws`.
=#

_draws_if(known::Bool, draws) = PartitionLayout(; draws = known ? draws : nothing)

partition_layout(s::PoissonStimulus) = _draws_if(s.param isa Union{PoissonFixed,PoissonInterval,PoissonVariable}, PrivateDraws())
partition_layout(s::CurrentStimulus) = _draws_if(s.param isa CurrentNoise, PrivateDraws())
partition_layout(s::BalancedStimulus) = _draws_if(true, PrivateDraws())      # a rate common to all neurons is drawn on the common stream
partition_layout(s::PoissonStimulusLayer) = _draws_if(s.param isa Union{PoissonLayer,PoissonLayerHet}, CommonDraws())
partition_layout(s::SpikeTimeStimulus) = _draws_if(s.param isa SpikeTimeStimulusParameter, CommonDraws())
