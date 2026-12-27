Network = NetLib.TransformerNet


netparams = NetLib.TransformerHP(
  nlayers = 4,
  nheads = 2,
  dense_intermediate_dim = 64
)


#=
Network = NetLib.SimpleNet

netparams = NetLib.SimpleNetHP(
  width=100,
  depth_common=4,
  use_batch_norm=false)

  =#



self_play = SelfPlayParams(
  sim=SimParams(
    num_games=5000,
    num_workers=128, 
    batch_size=128,
    use_gpu=true,
    reset_every=1,
    flip_probability=0.,
    alternate_colors=false),

  mcts=MctsParams(
    num_iters_per_turn=600,
    cpuct=3.0,
    temperature=PLSchedule([0, 20, 30], [1.0, 1.0, 0.3]),
    dirichlet_noise_ϵ=0.25,
    dirichlet_noise_α=1.0))

arena = ArenaParams(
  sim=SimParams(
    num_games=300,
    num_workers=15,
    batch_size=15,
    use_gpu=true,
    reset_every=1,
    flip_probability=0.,
    alternate_colors=true),
  mcts = self_play.mcts,
  update_threshold=0.00)

learning = LearningParams(
  use_gpu=true,
  use_position_averaging=false,
  samples_weighing_policy=CONSTANT_WEIGHT,
  rewards_renormalization=10,
  l2_regularization=1e-4,
  optimiser=Adam(lr=5e-3),
  batch_size=32,
  loss_computation_batch_size=2048,
  nonvalidity_penalty=1.,
  min_checkpoints_per_epoch=1,
  max_batches_per_checkpoint=5_000,
  num_checkpoints=1)

params = Params(
  arena=arena,
  self_play=self_play,
  learning=learning,
  num_iters=40,
  memory_analysis=nothing,
  ternary_outcome=false,
  use_symmetries=false,
    mem_buffer_size=PLSchedule(
  [      0,        15],
  [400_000, 1_000_000]))

benchmark_sim = SimParams(
  arena.sim;
  num_games=200,
  num_workers=20,
  batch_size=20)

benchmark = [
  Benchmark.Single(
    Benchmark.Full(self_play.mcts),
    benchmark_sim),
  Benchmark.Single(
    Benchmark.NetworkOnly(),
    benchmark_sim)]



experiment = Experiment(
  "latticeEnv_transformer_gram_matrix_attemtp", GameSpec(), params, Network, netparams, benchmark)


#=
experiment = Experiment(
  "latticeEnv_ntransformerattempt", GameSpec(), params, Network, netparams, benchmark)
  =#
