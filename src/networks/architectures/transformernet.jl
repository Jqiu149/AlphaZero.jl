using PositionalEmbeddings
using Flux



@kwdef struct TransformerHP
  n_layers:: Int
  n_heads:: Int
end


mutable struct TransformerNN<: TwoHeadNetwork
  gspec
  hyper
  common
  vhead
  phead
end


function TransformerNetLayer(dim::Int, nheads::Int)
  return Chain(SkipConnection(Chain(Attention(dim, nheads = nheads),LayerNorm(dim)), +),
              SkipConnection(Chain(Dense(dim => dim, gelu),LayerNorm(dim)), +))
end

function TransformerNN(n_layers::Int, n_heads:: Int )

  @assert length(GI.state_dim)== 2
  hidden_dim = GI.state_dim[2] #indim  ... tbh idk if we hwwant [1] or [2] but it's square so ig fine for us specifcally but.........
  outdim = GI.num_actions(gspec)

  flattened_indim= prod(GI.state_dim(gspec))


  transformer_layers = [TransformerNetLayer(hidden_dim, n_heads) for i in n_layers]

  common = Chain(
                 AbsEmbedding(hidden_dim),
                 transformer_layers,
                 Flatten
                 )

  vhead = Chain(
                 Dense(flattened_indim, hidden_dim, relu),
                 Dense(hidden_dim,div(hiden_dim,2),relu),
                 Dense(div(hidden_dim,2) , 1)
                 )
  phead = Chain(
                Dense(flattened_indim,hidden_dim,relu),
                Dense(hidden_dim,div(hidden_dim,2),relu),
                Dense( div(hidden_dim,2), outdim),
                softmax
                )
  TransformerNN(gspec, hyper, common, vhead, phead)
end



Network.HyperParams(::Type{TransformerNN}) =TransformerHP

function Base.copy(nn::TransformerNN)
  return TransformerNN(
    nn.gspec,
    nn.hyper,
    deepcopy(nn.common),
    deepcopy(nn.vhead),
    deepcopy(nn.phead)
  )
end




function TransformerLayer(dim::Int, nheads::Int)
  return Chain(SkipConnection(Chain(Attention(dim, nheads = nheads),LayerNorm(dim)), +),
              SkipConnection(Chain(Dense(dim => dim, gelu),LayerNorm(dim)), +))
end

function TransformerNN(n_layers::Int, n_heads:: Int )

  @assert length(GI.state_dim)== 2
  hidden_dim = GI.state_dim[2] #indim  ... tbh idk if we hwwant [1] or [2] but it's square so ig fine for us specifcally but.........
  outdim = GI.num_actions(gspec)

  flattened_indim= prod(GI.state_dim(gspec))


  transformer_layers = [TransformerLayer(hidden_dim, n_heads) for i in n_layers]

  common = Chain(
                 AbsEmbedding(hidden_dim),
                 transformer_layers,
                 Flatten
                 )

  vhead = Chain(
                 Dense(flattened_indim, hidden_dim, relu),
                 Dense(hidden_dim,div(hiden_dim,2),relu),
                 Dense(div(hidden_dim,2) , 1)
                 )
  phead = Chain(
                Dense(flattened_indim,hidden_dim,relu),
                Dense(hidden_dim,div(hidden_dim,2),relu),
                Dense( div(hidden_dim,2), outdim),
                softmax
                )
  TransformerNN(gspec, hyper, common, vhead, phead)
end



Network.HyperParams(::Type{TransformerNN}) =TransformerHP

function Base.copy(nn::TransformerNN)
  return TransformerNN(
    nn.gspec,
    nn.hyper,
    deepcopy(nn.common),
    deepcopy(nn.vhead),
    deepcopy(nn.phead)
  )
end


