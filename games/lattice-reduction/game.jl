# A simple grid world MDP
# All cells with reward are also terminal
# Environment created by: Zachary Sunberg

using AlphaZero
using LLLplus
using StaticArrays
using LinearAlgebra
using BlockDiagonals
using CommonRLInterface

const RL = CommonRLInterface

# To avoid episodes of unbounded length, we put an arbitrary limit to the length of an
# episode. Because time is not captured in the state, this introduces a slight bias in
# the value function.
const EPISODE_LENGTH_BOUND = 400
const n  = 2
const q  = 251
const lattice_dim = 2n
const STEP_PENALTY = 1e-5



#creating list of actions possible, each has associated 3 tuple. last entry tells you 'type''
#E_i,j matrix action is a triple of i,j and the sign (adding or subtracting)
const E_ij_tuple = ( (i,j, sgn) for i=1:lattice_dim-1 for j=i+1:lattice_dim for sgn in (1,-1))
#S_i has first entry being 'i' and last entry a 2 to denote the type
const S_i_tuple = ( (i,0,2) for i=1:lattice_dim-1)

# the end game action is a triple of 000

const action_list =  ((0,0,0), S_i_tuple..., E_ij_tuple...)




#=
mutable struct World <: AbstractEnv
  size::SVector{2, Int}
  rewards::Dict{SVector{2, Int}, Float64}
  state::SVector{2, Int}
  time :: Int
end
=#

mutable struct LatticeEnv <: AbstractEnv
  best_estimate:: Float32#could probably be named better but is best inital estimate for the basis we stated with, from LLL rn
  current_min::Float32 
  step :: Int
  game_end:: Bool
  state::SMatrix{lattice_dim, lattice_dim, Int,lattice_dim^2}
end


#=
function World()
  rewards = Dict(
    SA[9,3] =>  10.0,
    SA[8,8] =>   3.0,
    SA[4,3] => -10.0,
    SA[4,6] =>  -5.0)
  return World(
    SA[10, 10],
    rewards,
    SA[rand(1:10), rand(1:10)],
    0)
end
=#

function LatticeEnv()
  A = SMatrix{n, n, Int}(rand(0:q-1, n, n))
  M = Transpose( SMatrix{lattice_dim, lattice_dim, Int}([ q*I zeros(n,n) ;
        A I ]))
        #tranasposing b/c the lll function we're using acts on columns.
        # also i think columns are like stored contingoiusly not rows in julia so faster ig for copying later

  lll_reduced_matrix::SMatrix{lattice_dim, lattice_dim, Int}, = lll(M)

  return LatticeEnv(
    minimum(norm, eachcol(lll_reduced_matrix)),
    minimum(norm, eachcol(M)),
    0,
    false,
    M
    )
end


function RL.reset!(env::LatticeEnv)
  A = SMatrix{n, n, Int}(rand(0:q-1, n, n))
  M = Transpose( SMatrix{lattice_dim, lattice_dim, Int}([ q*I zeros(n,n) ;
        A I ]))
        #tranasposing b/c the lll function we're using acts on columns.
        # also i think columns are like stored contingoiusly not rows in julia so faster ig for copying later

  lll_reduced_matrix::SMatrix{lattice_dim, lattice_dim, Int}, = lll(M)


  env.best_estimate= minimum(norm, eachcol(lll_reduced_matrix))
  env.current_min = minimum(norm, eachcol(M))
  env.step = 0
  env.game_end = false
  env.state = M
end


RL.actions(env::LatticeEnv) = action_list
RL.observe(env::LatticeEnv) = transpose(env.state)*env.state

RL.terminated(env::LatticeEnv) =
  env.game_end || env.step > EPISODE_LENGTH_BOUND


function RL.act!(env::LatticeEnv, action)
  if action[3] == 0  # endgame
    env.game_end =  true
    return 0
  elseif action[3]==2 # S_i matrix action, corresponds to swapping cols i and i+1, multiplying new col i by -1
    @assert 1<=action[1]<lattice_dim
    i = action[1]

    new_state = MMatrix{lattice_dim, lattice_dim, Int}(env.state)
    new_state[:, i] = -env.state[:, i+1]
    new_state[:,i+1] = env.state[:, i ]
    new_state= SMatrix(new_state)

  else # E_ij matrix action (with specified sign). add/sub row j to row i
    @assert action[3] == -1 || action[3] == 1
    @assert 1<=action[1] < action[2] <=lattice_dim

    new_game_end=false

    i = action[1]
    j = action[2]
    sgn = action[3]

    new_state= MMatrix{lattice_dim, lattice_dim, Int}(env.state)
    new_state[:, i]+= sgn * env.state[:,j]
    new_state= SMatrix(new_state)
end
    env.step+=1
    env.state = new_state

    old_min = env.current_min
    env.current_min = minimum(norm, eachcol(env.state))

    return env.best_estimate/current_min -env.best_estimate/env. old_min  -STEP_PENALTY
end



#i keep thinking i'vewritten the reward wrong so like writing work to double check...
# basically we want a states reward to be bascially LLL_estimate / min_current_vector
# so like return from going from state to another is difference in those / change in score./value of the two positiosn.
# which is.... resulting place score subtract place came from?


RL.player(env::LatticeEnv) = 1 # An MDP is a one player game
RL.players(env::LatticeEnv) = [1]
#RL.observations(env::LatticeEnv) = []
RL.clone(env::LatticeEnv) = LatticeEnv(env.best_estimate, env.current_min, env.step, env.game_end, env.state)
RL.state(env::LatticeEnv) = env.state
RL.setstate!(env::LatticeEnv, s) = (env.state = s)
RL.valid_action_mask(env::LatticeEnv) = BitVector(ones(lattice_dim^2))



function GI.vectorize_state(env::LatticeEnv, state)
  v = Matrix(state)
end

function GI.action_string(env::LatticeEnv, a)
  if action[3] == 0  # endgame
      return "End_Game"
  elseif action[3]==2 # S_i matrix action, corresponds to swapping cols i and i+1, multiplying new col i by -1
    i = action[1]

    return "S_$i"
  else # E_ij matrix action (with specified sign). add/sub row j to row i
    @assert action[3] == -1 || action[3] == 1
    @assert 1<=action[1] < action[2] <=lattice_dim

    new_game_end=false

    i = action[1]
    j = action[2]
    sgn = action[3]

    return "E_{$i, $j}^{$sgn}"
end

end


function GI.render(env::LatticeEnv)
  display(env.state)
end

# Additional functions needed by AlphaZero.jl that are not present in
# CommonRlInterface.jl. Here, we provide them by overriding some functions from
# GameInterface. An alternative would be to pass them as keyword arguments to
# CommonRLInterfaceWrapper.


#=
function GI.render(env::World)
  for y in reverse(1:env.size[2])
    for x in 1:env.size[1]
      s = SA[x, y]
      r = get(env.rewards, s, 0.0)
      if env.state == s
        c = ("+",)
      elseif r > 0
        c = (crayon"green", "o")
      elseif r < 0
        c = (crayon"red", "o")
      else
        c = (crayon"dark_gray", ".")
      end
      print(c..., " ", crayon"reset")
    end
    println("")
  end
end
=#

#=


const action_names = ["r", "l", "u", "d"]

function GI.action_string(env::World, a)
  idx = findfirst(==(a), RL.actions(env))
  return isnothing(idx) ? "?" : action_names[idx]
end

function GI.parse_action(env::World, s)
  idx = findfirst(==(s), action_names)
  return isnothing(idx) ? nothing : RL.actions(env)[idx]
end

function GI.read_state(env::World)
  try
    s = split(readline())
    @assert length(s) == 2
    x = parse(Int, s[1])
    y = parse(Int, s[2])
    @assert 1 <= x <= env.size[1]
    @assert 1 <= y <= env.size[2]
    return SA[x, y]
  catch e
    return nothing
  end
end

GI.heuristic_value(::World) = 0.

=#

GameSpec() = CommonRLInterfaceWrapper.Spec(LatticeEnv())
