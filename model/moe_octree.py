import torch
from torch import nn, Tensor
from torch.nn import Embedding

from globals import OCTANT, OCCUPY_IDX, LEVEL_IDX, OCTANT_IDX, POS_IDX
from model.moe_octree_config import MoeOctreeConfig
from model.sinsoidal_position_encoder import SinusoidalPositionalEncoding3D
from model.switch_transformers import SwitchTransformersEncoderBlock, SwitchTransformersLayerNorm, \
    SwitchTransformersDecoderBlock


class MoeOctreeClassifier(nn.Module):
    def __init__(self, config: MoeOctreeConfig):
        super().__init__()
        self.dense = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout_rate)
        self.out_proj = nn.Linear(config.d_model, config.output_size)

    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = torch.tanh(hidden_states)
        hidden_states = self.dropout(hidden_states)
        logits = self.out_proj(hidden_states)
        return logits


class MoeOctree(nn.Module):

    def __init__(self, config: MoeOctreeConfig):
        super().__init__()
        self.config = config
        anchor_step = config.predict_context_len // config.anchor_num
        self.anchor_index = list(range(0, config.predict_context_len, anchor_step))
        self.occ_encoder = Embedding(config.occ_token_size, config.occ_embedding_dim, padding_idx=0)
        self.octant_encoder = Embedding(OCTANT + 1, config.octant_embedding_dim, padding_idx=0)
        self.depth_encoder = Embedding(config.max_octree_level + 1, config.level_embedding_dim)
        self.pos_encoder = SinusoidalPositionalEncoding3D(config)

        self.encoder_block = nn.ModuleList()
        self.decoder_block = nn.ModuleList()
        for i in range(config.num_layers):
            is_sparse = (
                    i % config.encoder_sparse_step == 1 or config.encoder_sparse_step == 1
            ) if config.encoder_sparse_step > 0 else False
            self.encoder_block.append(SwitchTransformersEncoderBlock(config, is_sparse))
            self.decoder_block.append(SwitchTransformersDecoderBlock(config, is_sparse))

        self.final_layer_norm = SwitchTransformersLayerNorm(config.d_model, eps=config.eps)
        self.dropout = nn.Dropout(config.dropout_rate)
        self.classifier = MoeOctreeClassifier(config)

    def _build_anchor_context(self, context: Tensor):
        mask_all_context = context.clone()
        mask_all_context[:, :, -1, OCCUPY_IDX] = 0
        part_known_context = mask_all_context.clone()
        part_known_context[:, self.anchor_index, -1, OCCUPY_IDX] = context[:, self.anchor_index, -1, OCCUPY_IDX]
        return mask_all_context, part_known_context

    def _encode_reference(self, refer_context: Tensor, refer_mask: Tensor):
        memory_hidden_states = self._get_embedding(refer_context)
        all_encoder_logits = [] if self.config.return_router_logits else None
        cached_memory_hidden_states = []

        for i, layer_module in enumerate(self.encoder_block):
            memory_hidden_states, encoder_logits = self.encoder_block[i](memory_hidden_states,
                                                                         key_padding_mask=refer_mask)
            if all_encoder_logits is not None and encoder_logits is not None:
                all_encoder_logits.append(encoder_logits)
            cached_memory_hidden_states.append(memory_hidden_states)

        return cached_memory_hidden_states, all_encoder_logits

    def _run_decoder(self, hidden_states: Tensor, cached_memory_hidden_states, context_mask: Tensor,
                     refer_mask: Tensor):
        all_decoder_logits = [] if self.config.return_router_logits else None

        for i, layer_module in enumerate(self.decoder_block):
            hidden_states, decoder_logits = self.decoder_block[i](hidden_states=hidden_states,
                                                                  memory_hidden_states=cached_memory_hidden_states[i],
                                                                  tgt_key_padding_mask=context_mask,
                                                                  memory_key_padding_mask=refer_mask)
            if all_decoder_logits is not None and decoder_logits is not None:
                all_decoder_logits.append(decoder_logits)

        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.dropout(hidden_states)
        logits = self.classifier(hidden_states)
        return logits, all_decoder_logits

    def _normalize_anchor_occupancy(self, anchor_occupancy: Tensor, cache: dict):
        if anchor_occupancy.dim() == 1:
            anchor_occupancy = anchor_occupancy.unsqueeze(0)
        if anchor_occupancy.dim() != 2:
            raise ValueError("anchor_occupancy must have shape [B, A] or [A]")

        anchor_context = cache["base_context"].clone()
        batch_size, anchor_len = anchor_occupancy.shape
        if batch_size != anchor_context.size(0):
            raise ValueError("anchor_occupancy batch size does not match cached context")
        if anchor_len == len(self.anchor_index):
            anchor_context[:, self.anchor_index, -1, OCCUPY_IDX] = anchor_occupancy
            return anchor_context
        if anchor_len == anchor_context.size(1):
            anchor_context[:, self.anchor_index, -1, OCCUPY_IDX] = anchor_occupancy[:, self.anchor_index]
            return anchor_context
        raise ValueError("anchor_occupancy length must match either anchor count or context length")

    def _get_embedding(self, context: Tensor):
        n, l, p, _ = context.shape
        occupy = context[:, :, :, OCCUPY_IDX]
        depth = context[:, :, :, LEVEL_IDX]
        octant = context[:, :, :, OCTANT_IDX]
        pos = context[:, :, :, POS_IDX]
        occupy_embedding = self.occ_encoder(occupy)
        depth_embedding = self.depth_encoder(depth)
        octant_embedding = self.octant_encoder(octant)
        pos_embedding = self.pos_encoder(pos)
        context_embedded = torch.cat((occupy_embedding, depth_embedding, octant_embedding), dim=-1).view(n, l, -1)
        hidden_state = torch.cat((context_embedded, pos_embedding), dim=-1)
        hidden_states = hidden_state.view(n, l, self.config.d_model)
        return hidden_states

    def forward_first_part(self, context, context_mask, refer_context, refer_mask, **kwargs):
        base_context, _ = self._build_anchor_context(context)
        cached_memory_hidden_states, all_encoder_logits = self._encode_reference(refer_context, refer_mask)
        hidden_states = self._get_embedding(base_context)
        anchor_logits, all_decoder_logits = self._run_decoder(hidden_states, cached_memory_hidden_states, context_mask,
                                                              refer_mask)
        cache = {
            "base_context": base_context,
            "context_mask": context_mask,
            "refer_mask": refer_mask,
            "cached_memory_hidden_states": cached_memory_hidden_states,
        }
        return anchor_logits[:, self.anchor_index, :], cache, all_encoder_logits, all_decoder_logits

    def forward_second_part(self, anchor_occupancy, cache, **kwargs):
        part_known_context = self._normalize_anchor_occupancy(anchor_occupancy, cache)
        hidden_states = self._get_embedding(part_known_context)
        logits, all_decoder_logits = self._run_decoder(hidden_states, cache["cached_memory_hidden_states"],
                                                       cache["context_mask"], cache["refer_mask"])
        return logits, all_decoder_logits

    def forward(self, context, context_mask, refer_context, refer_mask, **kwargs):
        _, part_known_context = self._build_anchor_context(context)
        anchor_logits, cache, all_encoder_logits, all_decoder_logits = self.forward_first_part(
            context, context_mask, refer_context, refer_mask, **kwargs
        )
        logits, second_decoder_logits = self.forward_second_part(part_known_context[:, self.anchor_index, -1, OCCUPY_IDX],
                                                                 cache, **kwargs)
        if all_decoder_logits is not None and second_decoder_logits is not None:
            all_decoder_logits.extend(second_decoder_logits)
        logits[:, self.anchor_index, :] = anchor_logits
        return logits, all_encoder_logits, all_decoder_logits
