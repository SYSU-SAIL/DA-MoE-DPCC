import os
from typing import Dict, List

import numpy as np
import torch

from utils.numpyAc import numpyAc
from utils.numpyAc.numpyAc import arithmeticCoding


class AsyncEncoder(object):
    def __init__(self, seq_len: int, save_path: str):
        self.seq_len = seq_len
        self.save_path = save_path

        if save_path:
            os.makedirs(self.save_path, exist_ok=True)

        self.queue: List[Dict] = []
        self.arithmetic_coder = arithmeticCoding()

    @staticmethod
    def _quantize_probs_to_numpy(probs: torch.Tensor) -> np.ndarray:
        probs_np = probs.detach().to(device="cpu", dtype=torch.float32).numpy()
        # np.floor(probs_np * 1000.0, out=probs_np)
        # probs_np /= 1000.0
        return probs_np

    def submit_encode(self, item):
        if isinstance(item["pdf"][0], np.ndarray):
            pdf = np.concatenate(item["pdf"], axis=0).astype(np.float32, copy=False)
        else:
            pdf = torch.cat(item["pdf"], dim=0).numpy().astype(np.float32)
        sym = torch.cat(item["sym"], dim=0).numpy().astype(np.int16)
        save_file = f"{self.save_path}/{item['index']:06d}.en" if self.save_path else None
        self.arithmetic_coder.encode(pdf, sym - 1, save_file)

    def encoder(self, probs, mask, sys, file_index):
        probs = self._quantize_probs_to_numpy(probs)
        sys = sys.detach().to(device="cpu")
        mask = mask.detach().to(device="cpu")
        index = file_index.detach().to(device="cpu")

        for i in range(probs.shape[0]):
            pdf = probs[i]
            sym_i = sys[i]
            mask_i = ~mask[i]
            pdf = pdf[mask_i.numpy()]
            sym_i = sym_i[mask_i]
            index_i = index[i].item()

            found_item = None
            for item in self.queue:
                if item["index"] == index_i:
                    found_item = item
                    break

            if found_item is not None:
                found_item["pdf"].append(pdf)
                found_item["sym"].append(sym_i)
            else:
                self.queue.append({
                    "index": index_i,
                    "pdf": [pdf],
                    "sym": [sym_i],
                })

            if len(self.queue) > self.seq_len:
                self.submit_encode(self.queue.pop(0))

    def end(self):
        for item in self.queue:
            self.submit_encode(item)

        print("All encoding tasks finished.")


class AsyncDecoder(object):
    def __init__(self, seq_len: int, bin_path: str):
        self.seq_len = seq_len
        self.bin_path = os.path.expanduser(bin_path) if os.path.exists(bin_path) else bin_path
        self.queue: List[Dict] = []

    @staticmethod
    def _quantize_probs_to_numpy(probs: torch.Tensor) -> np.ndarray:
        probs_np = probs.detach().to(device="cpu", dtype=torch.float32).numpy()
        # np.floor(probs_np * 1000.0, out=probs_np)
        # probs_np /= 1000.0
        return probs_np

    def decode(self, probs, data, batch_index):
        probs = self._quantize_probs_to_numpy(probs)
        mask = data["context_mask"][batch_index]
        index = data["file_index"][batch_index]
        byte_len = data["byte_len"][batch_index]

        sym = []
        for i in range(probs.shape[0]):
            pdf = probs[i]
            mask_i = ~mask[i]
            pdf = pdf[mask_i.cpu().numpy()]
            index_i = index[i].item()
            byte_len_i = byte_len[i].item()

            found_item = None
            for item in self.queue:
                if item["index"] == index_i:
                    found_item = item
                    break

            if found_item is not None:
                decoder = found_item["decoder"]
                sym_i = decoder.decode(pdf)
                sym.append(sym_i)
                found_item["debug"] = found_item["debug"] + sym_i
            else:
                bin_file_path = os.path.join(self.bin_path, f"{index_i:06d}.en")
                decoder_item = {
                    "index": index_i,
                    "decoder": numpyAc.arithmeticDeCoding(None, byte_len_i, 255, bin_file_path),
                    "debug": [],
                }
                sym_i = decoder_item["decoder"].decode(pdf)
                sym.append(sym_i)
                decoder_item["debug"] = sym_i
                self.queue.append(decoder_item)

            if len(self.queue) > self.seq_len:
                self.queue.pop(0)

        return sym
