import os
import threading

import numpy as np
import torch
from torch.utils.data import IterableDataset
import DEC_PCCX_PY

from globals import POS_IDX


class DecoderSet(IterableDataset):
    def __init__(self, bg_path: str, save_path: str, level_max=14, octree_level_clip=16, spatial_context_len=2048,
                 temporal_context_len=2048, backtrack_depth=3, max_bounding=262144, pos_factor=1, **kwargs):
        super().__init__()

        self.save_path = save_path
        os.makedirs(self.save_path, exist_ok=True)

        self.level_max = level_max
        self.octree_level_clip = octree_level_clip
        self.spatial_context_len = spatial_context_len
        self.temporal_context_len = temporal_context_len
        self.backtrack_depth = backtrack_depth + 1
        self.parent_len = backtrack_depth
        self.max_bounding = max_bounding
        self.pos_factor = pos_factor
        self.bg_path = bg_path
        self.file_paths = []

        bg_dir = os.path.expanduser(bg_path)
        for root, dirs, files in os.walk(bg_dir):
            for file in files:
                if file.endswith('.bg'):
                    self.file_paths.append(os.path.join(root, file))

        self.file_paths = sorted(self.file_paths)

        self.decode_api = None
        self.ready_event = threading.Event()

    @property
    def file_num(self):
        return len(self.file_paths)

    @staticmethod
    def _pad_stack_with_mask(xs, context_len):
        B = len(xs)

        out = torch.zeros((B, context_len, 4, 7), dtype=torch.int64)
        mask = torch.ones((B, context_len), dtype=torch.bool)

        for i, x in enumerate(xs):
            n = min(x.shape[0], context_len)
            out[i, :n].copy_(torch.from_numpy(x[:n]))
            mask[i, :n] = False

        return out, mask

    def _file_iterator(self):
        self.decode_api = DEC_PCCX_PY.DecodeAPI(self.file_paths, self.save_path, level_max=self.level_max,
                                                max_bounding=self.max_bounding,
                                                spatial_context_len=self.spatial_context_len,
                                                temporal_context_len=self.temporal_context_len,
                                                backtrack_depth=self.backtrack_depth)

        (context, refer_context, pc_file_indexs, byte_len) = self.decode_api.getNextContext()

        while context and len(context[0]) > 0:
            next_context, spatial_mask = self._pad_stack_with_mask(context, context_len=self.spatial_context_len)
            next_refer_context, temporal_mask = self._pad_stack_with_mask(refer_context,
                                                                          context_len=self.temporal_context_len)
            pc_file_index = torch.tensor(pc_file_indexs)
            byte_len = torch.tensor(byte_len)
            yield next_context, spatial_mask, next_refer_context, temporal_mask, pc_file_index, byte_len
            # ───────────────────────────── 根据信号量允许下一个样本对 ──────────────────────────────
            self.ready_event.wait()
            self.ready_event.clear()
            (context, refer_context, pc_file_indexs, byte_len) = self.decode_api.getNextContext()
            if not context:
                break

    def __iter__(self):
        for next_context, spatial_mask, next_refer_context, temporal_mask, pc_file_index, byte_len in self._file_iterator():
            # ──────────────────────── 统一占用码位置为0，并对level进行clip ─────────────────────────
            next_context[:, :, -1, 1] = 0
            next_context[:, :, :, 2] = np.clip(next_context[:, :, :, 2], a_min=None, a_max=self.octree_level_clip)
            next_refer_context[:, :, :, 2] = np.clip(next_refer_context[:, :, :, 2], a_min=None,
                                                     a_max=self.octree_level_clip)
            # ───────────────────────────── 坐标尺度补偿，缩放时要用到 ──────────────────────────────
            next_context[:, :, :, POS_IDX] = next_context[:, :, :, POS_IDX] * self.pos_factor
            next_refer_context[:, :, :, POS_IDX] = next_refer_context[:, :, :, POS_IDX] * self.pos_factor
            # ────────────────────────────────── 产生数据 ──────────────────────────────────
            yield {"context": next_context, "context_mask": spatial_mask, "refer_context": next_refer_context,
                   "refer_mask": temporal_mask, "file_index": pc_file_index, "byte_len": byte_len}

    def decode_next_batch(self, occupy: list[int]):
        self.decode_api.decodeNextBatch(occupy)

    def end_batch_input(self):
        self.decode_api.endBatchInput()
        self.ready_event.set()
