import torch
from rich.progress import Progress

from dataset.decoder_loader import DecoderSet
from utils.ansyc_ac import AsyncDecoder
from utils.inference import load_model


class DecoderAPI:
    def __init__(self, network_cfg: dict, check_point: str, batch_size=16, level_max=12, max_bounding=262144,
                 pos_factor=1, **kwargs):
        self.network_cfg = network_cfg
        self.check_point = check_point
        self.batch_size = batch_size
        self.level_max = level_max
        self.max_bounding = max_bounding
        self.pos_factor = pos_factor
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.moe_model = load_model(self.network_cfg, self.check_point, self.device)
        model_cfg = self.moe_model.config
        self.octree_level_clip = model_cfg.max_octree_level
        self.spatial_context_len = model_cfg.predict_context_len
        self.temporal_context_len = model_cfg.refer_context_len
        self.backtrack_depth = model_cfg.trace_parent_num
        self.softmax = torch.nn.Softmax(dim=-1)
        self.anchor_index = self.moe_model.anchor_index
        self.non_anchor_index = [i for i in range(self.moe_model.config.predict_context_len) if
                                 i not in self.anchor_index]
        self.async_decoder = None
        self.decoder_set = None

    @staticmethod
    def batch_slices(diag_batch: int, micro_b: int):
        for start in range(0, diag_batch, micro_b):
            end = min(start + micro_b, diag_batch)
            yield slice(start, end)

    @staticmethod
    def _phase_data(data, batch_slice, indices):
        return {
            "context_mask": data["context_mask"][batch_slice][:, indices],
            "file_index": data["file_index"][batch_slice],
            "byte_len": data["byte_len"][batch_slice],
        }

    def _decode_anchor_tensor(self, anchor_sym, anchor_mask):
        batch_size, anchor_len = anchor_mask.shape
        anchor_tensor = torch.zeros((batch_size, anchor_len), dtype=torch.long, device=self.device)
        for i, sym_i in enumerate(anchor_sym):
            valid_positions = (~anchor_mask[i]).nonzero(as_tuple=False).flatten()
            if valid_positions.numel() == 0:
                continue
            sym_tensor = torch.as_tensor(sym_i, dtype=torch.long, device=self.device)
            if sym_tensor.numel() != valid_positions.numel():
                raise RuntimeError("decoded anchor symbol length does not match valid anchor count")
            # anchor_tensor[i, valid_positions] = sym_tensor + 1
            anchor_tensor[i, valid_positions] = sym_tensor
        return anchor_tensor

    def _merge_symbols(self, anchor_sym, non_anchor_sym, context_mask):
        merged = []
        full_len = context_mask.size(1)
        for i in range(context_mask.size(0)):
            valid_positions = (~context_mask[i]).nonzero(as_tuple=False).flatten()
            full_sym = [0] * valid_positions.numel()
            anchor_iter = iter(anchor_sym[i])
            non_anchor_iter = iter(non_anchor_sym[i])
            for pos_idx, pos in enumerate(valid_positions.tolist()):
                if pos in self.anchor_index:
                    full_sym[pos_idx] = int(next(anchor_iter))
                else:
                    full_sym[pos_idx] = int(next(non_anchor_iter))
            merged.append(full_sym)
        return merged

    def decode_pcc_dir(self, bg_path: str, ply_path: str):
        self.async_decoder = AsyncDecoder(self.level_max + 2, bg_path)
        self.decoder_set = DecoderSet(bg_path, ply_path, self.level_max, self.octree_level_clip,
                                      self.spatial_context_len, self.temporal_context_len, self.backtrack_depth,
                                      self.max_bounding, self.pos_factor)
        file_number = self.decoder_set.file_num
        file_max_index = 0

        progress = Progress(auto_refresh=True)
        with progress, torch.no_grad():
            overall_task_bar = progress.add_task("Decoding", completed=1, total=file_number)
            for data in self.decoder_set:
                batch_num = data["context"].shape[0]
                for s in self.batch_slices(batch_num, self.batch_size):
                    context = data["context"][s].to(self.device)
                    context_mask = data["context_mask"][s].to(self.device)
                    refer_context = data["refer_context"][s].to(self.device)
                    refer_mask = data["refer_mask"][s].to(self.device)

                    anchor_logits, cache, _, _ = self.moe_model.forward_first_part(
                        context, context_mask, refer_context, refer_mask
                    )
                    anchor_probs = self.softmax(anchor_logits)
                    anchor_data = self._phase_data(data, s, self.anchor_index)
                    anchor_sym = self.async_decoder.decode(anchor_probs, anchor_data, slice(None))

                    anchor_tensor = self._decode_anchor_tensor(anchor_sym, anchor_data["context_mask"])
                    second_logits, _ = self.moe_model.forward_second_part(anchor_tensor, cache)
                    second_probs = self.softmax(second_logits[:, self.non_anchor_index, :])
                    non_anchor_data = self._phase_data(data, s, self.non_anchor_index)
                    non_anchor_sym = self.async_decoder.decode(second_probs, non_anchor_data, slice(None))

                    merged_sym = self._merge_symbols(anchor_sym, non_anchor_sym, data["context_mask"][s])
                    for batch_sym in merged_sym:
                        self.decoder_set.decode_next_batch(batch_sym)

                    current_max_index = data['file_index'].max().item()
                    if current_max_index > file_max_index:
                        update_num = current_max_index - file_max_index
                        file_max_index = current_max_index
                        progress.advance(overall_task_bar, update_num)

                self.decoder_set.end_batch_input()
