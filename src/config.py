from dataclasses import dataclass

@dataclass
class GPTConfig:
    """Configuration class for a GPT-style transformer model.

    Attributes:
        vocab_size (int): The size of the tokenizer vocabulary. Determines how many unique
            tokens the model can recognize. Default is 50257.
        n_ctx (int): The maximum context/window size (sequence length) that the model can handle.
            Default is 128.
        d_model (int): The dimensionality of the model's hidden states (embedding size).
            Default is 256.
        n_heads (int): The number of attention heads in each multi-head attention layer.
            Default is 8.
        d_head (int): The dimensionality of each attention head. Typically, d_model divided by n_heads.
            Default is 32.
        n_layers (int): The number of transformer layers (blocks) in the model.
            Default is 2.
    """
    vocab_size: int = 50257
    n_ctx: int = 128
    d_model: int = 256
    n_heads: int = 8
    d_head: int = 32
    n_layers: int = 2
