import os

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset
import DEC_PCCX_PY

from globals import POS_IDX


class EncoderSerialSet(IterableDataset):
    def __init__(self, dir_list: list, level_max=14, octree_level_clip=16, spatial_context_len=2048,
                 temporal_context_len=2048, backtrack_depth=3, max_bounding=262144, pos_factor=1,
                 bg_path="save_bg", **kwargs):
        self.level_max = level_max
        self.octree_level_clip = octree_level_clip
        self.spatial_context_len = spatial_context_len
        self.temporal_context_len = temporal_context_len
        self.backtrack_depth = backtrack_depth + 1
        self.parent_len = backtrack_depth
        self.max_bounding = max_bounding
        self.pos_factor = pos_factor
        self.dir_list = dir_list
        self.bg_path = bg_path
        self.file_paths = []
        for data_dir in dir_list:
            data_dir = os.path.expanduser(data_dir)
            for root, dirs, files in os.walk(data_dir):
                for file in files:
                    if file.endswith('.ply'):
                        self.file_paths.append(os.path.join(root, file))
        self.file_paths = sorted(self.file_paths)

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

    def __iter__(self):
        if self.bg_path:
            training_mode = False
        else:
            self.bg_path = "save_bg"
            training_mode = True
        encode_api = DEC_PCCX_PY.EncodeAPI(self.file_paths, self.bg_path, training_mode=training_mode,
                                           level_max=self.level_max, max_bounding=self.max_bounding,
                                           spatial_context_len=self.spatial_context_len,
                                           temporal_context_len=self.temporal_context_len,
                                           backtrack_depth=self.backtrack_depth)

        (context, refer_context, pc_file_indexs) = encode_api.getNextContext()
        while context and len(context[0]) > 0:
            next_context, spatial_mask = self._pad_stack_with_mask(context, context_len=self.spatial_context_len)
            next_refer_context, temporal_mask = self._pad_stack_with_mask(refer_context,
                                                                          context_len=self.temporal_context_len)
            pc_file_index = torch.tensor(pc_file_indexs)
            label = next_context[:, :, -1, 1].clone()
            next_context[:, :, -1, 1] = 0
            # ─────────────────────────────── 这里测试一下域问题 ────────────────────────────────
            next_context[:, :, :, POS_IDX] = next_context[:, :, :, POS_IDX] * self.pos_factor
            next_refer_context[:, :, :, POS_IDX] = next_refer_context[:, :, :, POS_IDX] * self.pos_factor

            next_context[:, :, :, 2] = torch.clip(next_context[:, :, :, 2], min=None, max=self.octree_level_clip)
            next_refer_context[:, :, :, 2] = torch.clip(next_refer_context[:, :, :, 2], min=None,
                                                        max=self.octree_level_clip)

            yield {"context": next_context, "context_mask": spatial_mask, "refer_context": next_refer_context,
                   "refer_mask": temporal_mask, "label": label, "file_index": pc_file_index}
            # ───────────────────────────── 根据信号量允许下一个样本对 ──────────────────────────────
            (context, refer_context, pc_file_indexs) = encode_api.getNextContext()
            if not context:
                break


def dict_list_collate(batch):
    """
    batch: List[dict], length = batch_size
    return: List[dict]
    """
    return batch


class EncoderSerialLoader(DataLoader):
    def __init__(self, dir_list: list[str], bg_path: str, level_max=12, octree_level_clip=14, spatial_context_len=2048,
                 temporal_context_len=2048, backtrack_depth=3, max_bounding=262144, pos_factor=1, **kwargs):
        self.dir_list = dir_list
        dataset = EncoderSerialSet(dir_list, level_max, octree_level_clip, spatial_context_len, temporal_context_len,
                                   backtrack_depth, max_bounding, pos_factor, bg_path)

        super().__init__(dataset, batch_size=1, num_workers=1, prefetch_factor=None, shuffle=False,
                         collate_fn=dict_list_collate, **kwargs)
