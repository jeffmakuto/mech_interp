import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """Multi-head causal self-attention module.

    This module implements scaled dot-product self-attention with multiple
    attention heads and a causal (autoregressive) mask, as used in GPT-style
    transformer models.
    """

    def __init__(self, d_model: int, n_head: int):
        """Initializes the SelfAttention module.

        Args:
            d_model (int): Dimensionality of the input embeddings.
            n_head (int): Number of attention heads.

        Raises:
            AssertionError: If d_model is not divisible by n_head.
        """
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"

        self.n_head = n_head
        self.d_head = d_model // n_head

        # Linear projections for queries, keys, and values
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies multi-head causal self-attention to the input.

        Args:
            x (torch.Tensor): Input tensor of shape
                `(batch_size, sequence_length, d_model)`.

        Returns:
            torch.Tensor: Output tensor of shape
            `(batch_size, sequence_length, d_model)` after applying
            self-attention and the final linear projection.
        """
        # x: [batch, seq, d_model]
        B, T, D = x.shape

        # Project queries, keys, and values
        Q = self.q_proj(x)  # [B, T, D]
        K = self.k_proj(x)  # [B, T, D]
        V = self.v_proj(x)  # [B, T, D]

        # Reshape for multi-head attention: [B, n_head, T, d_head]
        Q = Q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        K = K.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        V = V.view(B, T, self.n_head, self.d_head).transpose(1, 2)

        # Scaled dot-product attention scores
        scores = Q @ K.transpose(-2, -1) / (self.d_head ** 0.5)
        # scores: [B, n_head, T, T]

        # Causal mask (prevent attending to future tokens)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1)
        scores = scores.masked_fill(mask.bool(), float('-inf'))

        # Attention weights
        attn = F.softmax(scores, dim=-1)

        # Weighted sum of values
        out = attn @ V  # [B, n_head, T, d_head]

        # Merge attention heads
        out = out.transpose(1, 2).contiguous().view(B, T, D)

        # Final projection
        out = self.out_proj(out)

        return out


if __name__ == "__main__":
    import torch
    x = torch.rand(2, 10, 256)  # [batch, seq, d_model]
    attn = SelfAttention(d_model=256, n_head=8)
    out = attn(x)
    print(out.shape)
