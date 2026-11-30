import torch

from model.moe_octree import MoeOctree
from model.moe_octree_config import MoeOctreeConfig


def load_model(network_cfg, checkpoint, device):
    torch.use_deterministic_algorithms(True)
    config = MoeOctreeConfig(**network_cfg) if isinstance(network_cfg, dict) else network_cfg
    config.return_router_logits = False
    model = MoeOctree(config)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if not isinstance(state, dict) or not isinstance(state.get("model"), dict) or not state["model"]:
        raise ValueError(f"Expected a checkpoint with weights under the 'model' key: {checkpoint}")
    model.load_state_dict({key.removeprefix("module."): value for key, value in state["model"].items()})
    return model.to(device).eval()
