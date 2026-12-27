using Flux
using PositionalEmbeddings:AbsolutePE


@kwdef struct TransformerHP
  nlayers:: Int
  nheads:: Int
  dense_intermediate_dim::Int
end


mutable struct TransformerNet<: TwoHeadNetwork
  gspec
  hyper
  common
  vhead
  phead
end


function TransformerNetLayer(dim::Int, nheads::Int, dense_intermediate_dim:: Int)
  return Chain(SkipConnection(Chain(MultiHeadAttention(dim, nheads = nheads),first, LayerNorm(dim)), +),
	       SkipConnection(Chain(Dense(dim => dense_intermediate_dim, gelu),Dense(dense_intermediate_dim=> dim),LayerNorm(dim)), +))
end




swap_dims_1_2(x) = permutedims(x, (2,1,3))

function TransformerNet(gspec::AbstractGameSpec, hyper::TransformerHP)
  @assert length(GI.state_dim(gspec))== 2
  hidden_dim = GI.state_dim(gspec)[1] #indim  ... tbh idk if we hwwant [1] or [2] but it's square so ig fine for us specifcally but.........
  outdim = GI.num_actions(gspec)

  flattened_indim= prod(GI.state_dim(gspec))

  transformer_layers = [TransformerNetLayer(hidden_dim, hyper.nheads, hyper.dense_intermediate_dim) for i in 1:hyper.nlayers]

  common = Chain(
		 swap_dims_1_2,
                 AbsolutePE(hidden_dim, hidden_dim),
		 swap_dims_1_2,
                 transformer_layers...,
                 flatten
                 )

  vhead = Chain(
                 Dense(flattened_indim, hidden_dim, relu),
                 Dense(hidden_dim,div(hidden_dim,2),relu),
                 Dense(div(hidden_dim,2) , 1)
                 )
  phead = Chain(
                Dense(flattened_indim,hidden_dim,relu),
                Dense(hidden_dim,div(hidden_dim,2),relu),
                Dense( div(hidden_dim,2), outdim),
                softmax
                )
  TransformerNet(gspec, hyper, common, vhead, phead)
end



Network.HyperParams(::Type{TransformerNet}) =TransformerHP

function Base.copy(nn::TransformerNet)
  return TransformerNet(
    nn.gspec,
    nn.hyper,
    deepcopy(nn.common),
    deepcopy(nn.vhead),
    deepcopy(nn.phead)
  )
end





