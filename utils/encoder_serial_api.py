import torch
from rich.progress import Progress

from dataset.encoder_serial import EncoderSerialLoader
from utils.ansyc_ac import AsyncEncoder
from utils.encoding_executor import EncodingExecutor
from utils.inference import load_model


class EncodeSerialAPI:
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

    def _batch_slices(self, diag_batch: int):
        for start in range(0, diag_batch, self.batch_size):
            end = min(start + self.batch_size, diag_batch)
            yield slice(start, end)

    def encode_pcc_dir(self, pcc_dir: str, bg_path: str):
        pcc_dir = [pcc_dir]
        encoder_loader = EncoderSerialLoader(pcc_dir, bg_path, self.level_max, self.octree_level_clip,
                                             self.spatial_context_len, self.temporal_context_len, self.backtrack_depth,
                                             self.max_bounding, self.pos_factor)
        file_number = encoder_loader.dataset.file_num
        file_max_index = 0
        progress = Progress(auto_refresh=True)
        progress.start()
        overall_task_bar = progress.add_task("Encoding", completed=1, total=file_number)
        async_encoder = AsyncEncoder(self.level_max + 1, bg_path)

        try:
            with EncodingExecutor() as executor:
                with torch.no_grad():
                    for data in encoder_loader:
                        executor.check()
                        data = data[0]
                        batch_size = data["context"].shape[0]
                        for s in self._batch_slices(batch_size):
                            executor.check()
                            context = data['context'][s].to(self.device)
                            context_mask = data['context_mask'][s].to(self.device)
                            refer_context = data['refer_context'][s].to(self.device)
                            refer_mask = data['refer_mask'][s].to(self.device)
                            label = data['label'][s].to(self.device)

                            anchor_logits, cache, _, _ = self.moe_model.forward_first_part(
                                context, context_mask, refer_context, refer_mask
                            )
                            anchor_probs = self.softmax(anchor_logits).detach().to(device="cpu")
                            anchor_mask = data['context_mask'][s][:, self.anchor_index].detach().to(device="cpu")
                            anchor_label = data['label'][s][:, self.anchor_index].detach().to(device="cpu")
                            file_index = data['file_index'][s].detach().to(device="cpu")
                            executor.submit(async_encoder.encoder, anchor_probs,
                                            anchor_mask, anchor_label, file_index)

                            second_logits, _ = self.moe_model.forward_second_part(label[:, self.anchor_index], cache)
                            second_probs = self.softmax(second_logits[:, self.non_anchor_index, :]).detach().to(
                                device="cpu")
                            non_anchor_mask = data['context_mask'][s][:, self.non_anchor_index].detach().to(device="cpu")
                            non_anchor_label = data['label'][s][:, self.non_anchor_index].detach().to(device="cpu")
                            executor.submit(async_encoder.encoder, second_probs,
                                            non_anchor_mask, non_anchor_label, file_index)
                            del anchor_logits, anchor_probs, second_logits, second_probs, cache
                            del context, context_mask, refer_context, refer_mask, label

                            current_max_index = data['file_index'][s].max().item()
                            if current_max_index > file_max_index:
                                update_num = current_max_index - file_max_index
                                file_max_index = current_max_index
                                progress.advance(overall_task_bar, update_num)
            async_encoder.end()
        finally:
            # 编码或推理异常时也关闭进度显示，并保留原始异常。
            progress.stop()
        del async_encoder
        del encoder_loader
