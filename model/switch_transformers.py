# Portions adapted from Switch Transformers.
# Copyright 2022 SwitchTransformers Authors and HuggingFace Inc. team.
# Licensed under Apache-2.0 for those portions.

import time
from typing import Any

import torch
from torch import nn, jit
from torch.nn import TransformerEncoderLayer, TransformerDecoderLayer, LayerNorm
from transformers.activations import ACT2FN
from transformers.modeling_outputs import MoEModelOutputWithPastAndCrossAttentions

from model.moe_octree_config import MoeOctreeConfig


class SwitchTransformersDecoderBlock(nn.Module):
    def __init__(self, config: MoeOctreeConfig, is_sparse=False):
        super(SwitchTransformersDecoderBlock, self).__init__()
        self.is_sparse = is_sparse
        self.layer = nn.ModuleList()
        self.layer.append(TransformerEncoderLayer(d_model=config.d_model, nhead=config.attention_heads,
                                                  dim_feedforward=config.dim_feedforward, dropout=config.dropout_rate,
                                                  batch_first=True, norm_first=True, bias=True))
        self.layer.append(TransformerDecoderLayer(d_model=config.d_model, nhead=config.attention_heads,
                                                  dim_feedforward=config.dim_feedforward, dropout=config.dropout_rate,
                                                  batch_first=True, norm_first=True, bias=True))
        self.layer.append(SwitchTransformersLayerFF(config, is_sparse=self.is_sparse))

    def forward(self, hidden_states, memory_hidden_states, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None):

        hidden_states = self.layer[0](hidden_states, src_mask=tgt_mask, src_key_padding_mask=tgt_key_padding_mask)
        # clamp inf values to enable fp16 training
        if hidden_states.dtype == torch.float16 and torch.isinf(hidden_states).any():
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        hidden_states = self.layer[1](hidden_states, memory_hidden_states, tgt_mask, memory_mask, tgt_key_padding_mask,
                                      memory_key_padding_mask)

        # clamp inf values to enable fp16 training
        if hidden_states.dtype == torch.float16 and torch.isinf(hidden_states).any():
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        router_logits = None
        if self.is_sparse:
            hidden_states, router_logits = self.layer[-1](hidden_states)
        else:
            hidden_states = self.layer[-1](hidden_states)
        # clamp inf values to enable fp16 training
        if hidden_states.dtype == torch.float16 and torch.isinf(hidden_states).any():
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        return hidden_states, router_logits


class SwitchTransformersEncoderBlock(nn.Module):
    def __init__(self, config: MoeOctreeConfig, is_sparse=False):
        super(SwitchTransformersEncoderBlock, self).__init__()
        self.is_sparse = is_sparse
        self.layer = nn.ModuleList()
        self.layer.append(TransformerEncoderLayer(d_model=config.d_model, nhead=config.attention_heads,
                                                  dim_feedforward=config.dim_feedforward, dropout=config.dropout_rate,
                                                  batch_first=True, norm_first=True, bias=True))
        self.layer.append(SwitchTransformersLayerFF(config, is_sparse=self.is_sparse))

    def forward(self, hidden_states, attention_mask=None, key_padding_mask=None):
        hidden_states = self.layer[0](hidden_states, src_mask=attention_mask, src_key_padding_mask=key_padding_mask)

        # clamp inf values to enable fp16 training
        if hidden_states.dtype == torch.float16 and torch.isinf(hidden_states).any():
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        router_logits = None
        if self.is_sparse:
            hidden_states, router_logits = self.layer[-1](hidden_states)
        else:
            hidden_states = self.layer[-1](hidden_states)

        # clamp inf values to enable fp16 training
        if hidden_states.dtype == torch.float16 and torch.isinf(hidden_states).any():
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        return hidden_states, router_logits


class SwitchTransformersDenseActDense(nn.Module):
    def __init__(self, config: MoeOctreeConfig):
        super().__init__()
        self.wi = nn.Linear(config.d_model, config.dim_feedforward, bias=False)
        self.wo = nn.Linear(config.dim_feedforward, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout_rate)
        self.act = ACT2FN[config.dense_act_fn]

    def forward(self, hidden_states):
        hidden_states = self.wi(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.dropout(hidden_states)
        if (
                isinstance(self.wo.weight, torch.Tensor)
                and hidden_states.dtype != self.wo.weight.dtype
                and self.wo.weight.dtype != torch.int8
        ):
            hidden_states = hidden_states.to(self.wo.weight.dtype)
        hidden_states = self.wo(hidden_states)
        return hidden_states


class SwitchTransformersExperts(nn.ModuleDict):
    def __init__(self, config: MoeOctreeConfig):
        super().__init__()
        self.num_experts = config.num_experts
        for idx in range(config.num_experts):
            self[f"expert_{idx}"] = SwitchTransformersDenseActDense(config)

    def forward(
            self, hidden_states: torch.Tensor, selected_experts: torch.Tensor, routing_weights: torch.Tensor
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        # 每个 token 只分配给一个专家；按专家收集 token，不执行无人命中的专家网络。
        # 使用 Python 专家编号，避免将 GPU 上的专家编号转换为字符串时发生额外同步。
        for expert_idx in range(self.num_experts):
            token_indices = torch.where(selected_experts == expert_idx)[0]
            if token_indices.numel() == 0:
                continue
            current_state = hidden_states.index_select(0, token_indices)
            # 权重是该 token 所选专家的 softmax 概率，保留梯度供 router 训练。
            current_hidden_states = self[f"expert_{expert_idx}"](current_state)
            current_hidden_states = current_hidden_states * routing_weights.index_select(0, token_indices)
            # Top-1 下 token 索引不重复，直接写回即可，无须 index_add_ 累加。
            final_hidden_states.index_copy_(0, token_indices, current_hidden_states.to(hidden_states.dtype))

        # 训练时让未命中专家的参数也进入计算图，兼容 DDP 的 unused parameter 检查。
        # 仅访问一个参数元素即可建立零梯度连接，避免对全部专家参数做求和。
        # eval() 推理不执行此分支，也不会执行未命中专家的前向计算。
        if self.training:
            dummy = 0.0
            for expert in self.values():
                for parameter in expert.parameters():
                    dummy = dummy + 0.0 * parameter.reshape(-1)[0]
            final_hidden_states = final_hidden_states + dummy

        return final_hidden_states


class SwitchTransformersSparseMLP(nn.Module):  # inherit from mixtral
    def __init__(self, config: MoeOctreeConfig):
        super().__init__()
        self.config = config
        self.router = SwitchTransformersTop1Router(config)
        self.experts = SwitchTransformersExperts(config)

    def forward(self, hidden_states: torch.Tensor) -> tuple[Any, Any]:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, hidden_dim)
        # 概率用于加权专家输出，原始 logits 单独保留给深度路由监督损失。
        routing_weights, selected_experts, router_logits = self.router(hidden_states)
        hidden_states = self.experts(hidden_states, selected_experts, routing_weights)
        hidden_states = hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        router_logits = router_logits.reshape(batch_size, sequence_length, self.config.num_experts)
        return hidden_states, router_logits


class SwitchTransformersTop1Router(nn.Module):
    """
    Router using tokens choose top-1 experts assignment.

    Dropless top-1 routing: every token chooses exactly one expert.
    Experts with no assigned tokens are skipped by SwitchTransformersExperts.

    """

    def __init__(self, config: MoeOctreeConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.expert_capacity = config.expert_capacity
        self.classifier = nn.Linear(config.d_model, self.num_experts, bias=config.router_bias)
        self.jitter_noise = config.router_jitter_noise
        self.ignore_padding_tokens = config.router_ignore_padding_tokens
        self.dtype = getattr(torch, config.router_dtype)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""
        Computes router probabilities from input hidden states.

        Args:
            hidden_states (`torch.Tensor`):
                Flattened token states with shape (num_tokens, hidden_dim).
        Returns:
            router_probabilities (`torch.Tensor`):
                Selected expert probabilities with shape (num_tokens, 1).
            expert_indices (`torch.Tensor`):
                Selected expert indices with shape (num_tokens,).
            router_logits (`torch.Tensor`):
                Raw logits with shape (num_tokens, num_experts), used for routing supervision.
        """
        # float32 is used to ensure stability. See the discussion of "selective precision" in
        # https://huggingface.co/papers/2101.03961.
        # We also store the previous dtype to cast back the output to the previous dtype
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(self.dtype)
        if self.training and self.jitter_noise > 0:
            # Multiply the token inputs by the uniform distribution - adding some noise
            # 不原地修改输入，避免训练时影响专家输入及反向传播保存的张量。
            hidden_states = hidden_states * torch.empty_like(hidden_states).uniform_(1.0 - self.jitter_noise, 1.0 + self.jitter_noise)
        out_router_logits = self.classifier(hidden_states)

        # Apply Softmax and cast back to the original `dtype`
        router_probs = nn.functional.softmax(out_router_logits, dim=-1, dtype=self.dtype)
        # 在 router 精度下选出最高概率专家，再转换权重类型，避免低精度舍入改变选择。
        routing_weights, expert_index = torch.max(router_probs, dim=-1)
        routing_weights = routing_weights.unsqueeze(-1).to(input_dtype)
        # 训练和推理均不丢弃 token。expert_capacity 保留用于配置兼容，当前不截断。
        # 原实现沿长度为 1 的维度做 cumsum，实际上也未限制专家容量。
        return routing_weights, expert_index, out_router_logits


class SwitchTransformersLayerFF(nn.Module):
    r"""
    Switch Transformers Feed Forward layer module. This is a wrapper around the Mixture of Experts module.

    Parameters:
        config : ([`SwitchTransformersConfig`]): Model configuration class with all the parameters of the model.
            Initializing with a config file does not load the weights associated with the model, only the
            configuration. Check out the [`~PreTrainedModel.from_pretrained`] method to load the model weights.
        is_sparse (`bool`):
            Whether the MLP layer is a `Sparse` layer (contains a Mixture of Experts) or not
    """

    def __init__(self, config: MoeOctreeConfig, is_sparse=False):
        super().__init__()
        self.is_sparse = is_sparse

        # Check if it is a sparse layer, if not then it is a dense layer
        if not self.is_sparse:
            self.mlp = SwitchTransformersDenseActDense(config)
        else:
            self.mlp = SwitchTransformersSparseMLP(config)

        self.layer_norm = SwitchTransformersLayerNorm(config.d_model, eps=config.eps)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, hidden_states, **kwargs):
        forwarded_states = self.layer_norm(hidden_states)
        if self.is_sparse:
            forwarded_states, router_logits = self.mlp(forwarded_states)
        else:
            forwarded_states = self.mlp(forwarded_states)
            router_logits = None
        output = hidden_states + self.dropout(forwarded_states)
        if self.is_sparse:
            return output, router_logits
        else:
            return output


class SwitchTransformersLayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        Construct a layernorm module in the SWITCH_TRANSFORMERS style. No bias and no subtraction of mean.
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        # SWITCH_TRANSFORMERS uses a layer_norm which only scales and doesn't shift, which is also known as Root Mean
        # Square Layer Normalization https://huggingface.co/papers/1910.07467 thus variance is calculated
        # w/o mean and there is no bias. Additionally we want to make sure that the accumulation for
        # half-precision inputs is done in fp32

        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)

        # convert into half-precision if necessary
        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            hidden_states = hidden_states.to(self.weight.dtype)

        return self.weight * hidden_states
