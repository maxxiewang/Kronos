"""Sample individual Kronos paths using the validated shared-prefix 4-hour backtest decoder."""
import numpy as np
import torch

from model.kronos import top_k_top_p_filtering

TEMPERATURE = 0.8
TOP_P = 0.85


def sample_tokens(logits, uniforms):
    scaled = logits.cpu() / TEMPERATURE
    filtered = top_k_top_p_filtering(scaled, top_k=0, top_p=TOP_P)
    cdf = filtered.softmax(dim=-1).cumsum(dim=-1).contiguous()
    return torch.searchsorted(cdf, torch.from_numpy(uniforms).contiguous(), right=True).clamp_max(cdf.size(-1)-1)


def project(layer, states, attention):
    batch, count, _ = states.shape
    return layer(states).view(batch, count, attention.n_heads, attention.head_dim).transpose(1, 2)


def rotate(attention, vectors, begin, length):
    cos, sin = attention.rotary._update_cos_sin_cache(vectors, begin+length)
    return (vectors*cos[:,:,begin:]+attention.rotary._rotate_half(vectors)*sin[:,:,begin:])


def prefill(blocks, prefix):
    cache = []
    for block in blocks:
        attention = block.self_attn
        normalized = block.norm1(prefix)
        key = rotate(attention, project(attention.k_proj, normalized, attention), 0, prefix.shape[1])
        value = project(attention.v_proj, normalized, attention)
        cache.append((key,value))
        prefix = block(prefix)
    return prefix, cache


def as_paths(tensor, batch, paths):
    return tensor.reshape(batch,paths,*tensor.shape[1:]).transpose(1,2)


def add_tail(tail, key, value, batch, paths):
    key = as_paths(key,batch,paths)
    value = as_paths(value,batch,paths)
    if tail is not None:
        key = torch.cat((tail[0],key),dim=-2)
        value = torch.cat((tail[1],value),dim=-2)
    return key,value


def attend(attention, queries, prefix, tail, batch, paths):
    q = as_paths(queries,batch,paths).squeeze(-2)
    weights_past = q @ prefix[0].transpose(-1,-2)
    if tail is None:
        weights = (weights_past * attention.head_dim**-.5).softmax(dim=-1)
        attended = weights @ prefix[1]
    else:
        tail_key,tail_value = tail
        weights_tail = (q.unsqueeze(-2) @ tail_key.transpose(-1,-2)).squeeze(-2)
        weights = (torch.cat((weights_past,weights_tail),dim=-1)*attention.head_dim**-.5).softmax(dim=-1)
        width = prefix[0].shape[-2]
        attended = weights[...,:width] @ prefix[1]
        attended += (weights[...,width:].unsqueeze(-2) @ tail_value).squeeze(-2)
    return attention.out_proj(attended.transpose(1,2).reshape(batch*paths,1,attention.d_model))


def step_blocks(blocks, token, cache, tail, position, batch, paths):
    for index, block in enumerate(blocks):
        attention = block.self_attn
        normalized = block.norm1(token)
        query = rotate(attention,project(attention.q_proj,normalized,attention),position,1)
        key = rotate(attention,project(attention.k_proj,normalized,attention),position,1)
        value = project(attention.v_proj,normalized,attention)
        tail[index] = add_tail(tail[index],key,value,batch,paths)
        token = token + attend(attention,query,cache[index],tail[index],batch,paths)
        token = token + block.ffn(block.norm2(token))
    return token


def generate_cached(model, tokenizer, x, stamp, uniforms):
    batch,length,_ = x.shape
    horizons,_,_,paths = uniforms.shape
    assert length+horizons <= 512
    ids = tokenizer.encode(x,half=True)
    first_emb = model.embedding(ids)+model.time_emb(stamp[:,:length])
    if horizons == 1:
        # One-step forecasts never decode a second token pair. No model KV cache is read.
        contexts, prefix = first_emb, []
        for block in model.transformer:
            contexts = block(contexts)
    else:
        contexts,prefix = prefill(model.transformer,first_emb)
    contexts = model.norm(contexts)
    tail = [None]*len(prefix)

    dependency = model.dep_layer
    attention = dependency.cross_attn
    dep_prefix = (project(attention.k_proj,contexts,attention),project(attention.v_proj,contexts,attention))
    dep_tail = None
    terminal = contexts[:,-1:].repeat_interleave(paths,dim=0)
    base_logits = model.head(contexts[:,-1:]).squeeze(1)
    generated = []
    for step in range(horizons):
        if step == 0:
            pre = sample_tokens(base_logits,uniforms[step,0]).reshape(-1,1)
        else:
            logits = model.head(terminal).squeeze(1)
            pre = sample_tokens(logits,uniforms[step,0].reshape(-1,1))
        query = project(attention.q_proj,model.embedding.emb_s1(pre),attention)
        sibling = attend(attention,query,dep_prefix,dep_tail,batch,paths)
        fine_logits = model.head.cond_forward(dependency.norm(terminal+sibling)).squeeze(1)
        post = sample_tokens(fine_logits,uniforms[step,1].reshape(-1,1))
        generated.append((pre,post))
        if step+1 < horizons:
            when = stamp[:,length+step:length+step+1].repeat_interleave(paths,dim=0)
            token = model.embedding((pre,post))+model.time_emb(when)
            terminal = model.norm(step_blocks(model.transformer,token,prefix,tail,length+step,batch,paths))
            dep_tail = add_tail(dep_tail,project(attention.k_proj,terminal,attention),
                               project(attention.v_proj,terminal,attention),batch,paths)

    decoded_prefix = tokenizer.post_quant_embed(tokenizer.indices_to_bits(ids,half=True))
    _, decoder_cache = prefill(tokenizer.decoder,decoded_prefix)
    decoder_tail = [None]*len(decoder_cache)
    results = []
    for step,tokens in enumerate(generated):
        word = tokenizer.post_quant_embed(tokenizer.indices_to_bits(tokens,half=True))
        decoded = step_blocks(tokenizer.decoder,word,decoder_cache,decoder_tail,length+step,batch,paths)
        results.append(tokenizer.head(decoded).reshape(batch,paths,-1))
    return torch.stack(results,dim=2), generated


def generate_reference(model, tokenizer, x, stamp, uniforms):
    batch,length,_ = x.shape
    horizons,_,_,paths = uniforms.shape
    ids = [item.repeat_interleave(paths,dim=0) for item in tokenizer.encode(x,half=True)]
    expanded_stamp = stamp.repeat_interleave(paths,dim=0)
    generated = []
    for step in range(horizons):
        logits,context = model.decode_s1(*ids,expanded_stamp[:,:length+step])
        pre = sample_tokens(logits[:,-1],uniforms[step,0].reshape(-1,1))
        logits = model.decode_s2(context,pre)
        post = sample_tokens(logits[:,-1],uniforms[step,1].reshape(-1,1))
        generated.append((pre,post))
        ids = [torch.cat((a,b),dim=1) for a,b in zip(ids,(pre,post))]
    return tokenizer.decode(ids,half=True)[:,-horizons:].reshape(batch,paths,horizons,-1), generated


def normalize(x):
    mean = x.mean(axis=1,keepdims=True)
    scale = x.std(axis=1,keepdims=True)+np.float32(1e-5)
    return np.clip((x-mean)/scale,-5,5),mean,scale
