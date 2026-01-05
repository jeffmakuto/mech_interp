"""
Activation inspection script for a GPT-style model.

This script:
    - Instantiates a small GPT model
    - Runs a forward pass on random token inputs
    - Registers forward hooks on attention and MLP modules
    - Captures and prints intermediate activations

This is useful for debugging and mechanistic interpretability experiments.
"""
import torch
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from model import GPT
from config import GPTConfig
from attention import SelfAttention
from torch import nn

# ---- Setup ----
device = "cuda" if torch.cuda.is_available() else "cpu"
config = GPTConfig(vocab_size=100, n_ctx=16, d_model=128, n_heads=4, n_layers=2)
model = GPT(config).to(device)
model.eval()

# ---- Generate some random tokens ----
tokens = torch.randint(0, config.vocab_size, (1, config.n_ctx), device=device)

# ---- Forward pass while recording activations ----
activations = {}


def save_activation_hook(name: str):
    """Creates a forward hook that saves module activations.

    Args:
        name (str): Key under which the activation tensor will be stored
            in the global `activations` dictionary.

    Returns:
        Callable: A hook function compatible with `register_forward_hook`
        that saves the module output.
    """
    def hook(module, input, output):
        activations[name] = output.detach()
    return hook


# Register hooks on Transformer blocks
for i, block in enumerate(model.blocks):
    attn_module: nn.Module = block.attn  # type: ignore[assignment]
    mlp_module: nn.Module = block.mlp  # type: ignore[assignment]
    attn_module.register_forward_hook(save_activation_hook(f"block{i}_attn"))
    mlp_module.register_forward_hook(save_activation_hook(f"block{i}_mlp"))

# Run forward pass
logits = model(tokens)

# ---- Inspect activations ----
for name, act in activations.items():
    print(
        f"{name}: shape={act.shape}, "
        f"min={act.min():.2f}, "
        f"max={act.max():.2f}, "
        f"mean={act.mean():.2f}"
    )
