import torch
import torch.nn as nn
from config import GPTConfig
import torch.nn.functional as F
from attention import SelfAttention


class TokenEmbedding(nn.Module):
    """Token and positional embedding layer for a GPT model.

    This layer converts token IDs into dense vectors and adds positional embeddings
    so the model can distinguish token order.

    Attributes:
        token_embedding (nn.Embedding): Embedding layer mapping token IDs to vectors of size `d_model`.
        position_embedding (nn.Embedding): Embedding layer mapping position indices to vectors of size `d_model`.
    """

    def __init__(self, config: GPTConfig):
        """Initializes the TokenEmbedding layer.

        Args:
            config (GPTConfig): Configuration object containing model hyperparameters,
                such as vocab size, context size, and embedding dimension.
        """
        super().__init__()
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.d_model
        )
        self.position_embedding = nn.Embedding(
            config.n_ctx, config.d_model
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Forward pass for the embedding layer.

        Args:
            tokens (torch.Tensor): Input tensor of token IDs with shape `(batch_size, sequence_length)`.

        Returns:
            torch.Tensor: Tensor of shape `(batch_size, sequence_length, d_model)` containing
            token embeddings combined with positional embeddings.
        """
        batch, seq = tokens.shape

        tok_emb = self.token_embedding(tokens)
        positions = torch.arange(seq, device=tokens.device)
        pos_emb = self.position_embedding(positions)

        return tok_emb + pos_emb


class MLP(nn.Module):
    """Feed-forward (MLP) block used in a transformer layer.

    This module applies a two-layer fully connected network with a non-linear
    activation in between. It is applied independently at each position in
    the sequence.
    """

    def __init__(self, d_model: int):
        """Initializes the MLP block.

        Args:
            d_model (int): Dimensionality of the model embeddings.
        """
        super().__init__()
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the feed-forward network to the input.

        Args:
            x (torch.Tensor): Input tensor of shape
                `(batch_size, sequence_length, d_model)`.

        Returns:
            torch.Tensor: Output tensor of shape
            `(batch_size, sequence_length, d_model)`.
        """
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Single transformer block used in a GPT-style model.

    This block consists of:
    - Layer normalization
    - Multi-head causal self-attention with a residual connection
    - Layer normalization
    - Feed-forward (MLP) network with a residual connection
    """

    def __init__(self, config: GPTConfig):
        """Initializes the TransformerBlock.

        Args:
            config (GPTConfig): Configuration object containing model hyperparameters.
        """
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = SelfAttention(
            d_model=config.d_model,
            n_head=config.n_heads
        )
        self.ln2 = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the transformer block to the input.

        Args:
            x (torch.Tensor): Input tensor of shape
                `(batch_size, sequence_length, d_model)`.

        Returns:
            torch.Tensor: Output tensor of shape
                `(batch_size, sequence_length, d_model)`.
        """
        # Self-attention block with residual connection
        x = x + self.attn(self.ln1(x))

        # Feed-forward block with residual connection
        x = x + self.mlp(self.ln2(x))

        return x


class GPT(nn.Module):
    """GPT-style autoregressive transformer language model.

    This model consists of:
        - Token and positional embeddings
        - A stack of transformer blocks (attention + MLP)
        - Final layer normalization
        - Output projection to vocabulary logits
    """

    def __init__(self, config: GPTConfig):
        """Initializes the GPT model.

        Args:
            config (GPTConfig): Configuration object containing model hyperparameters.
        """
        super().__init__()
        self.config = config

        # Token and positional embeddings
        self.embed = TokenEmbedding(config)

        # Stack of Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])

        # Final LayerNorm
        self.ln_f = nn.LayerNorm(config.d_model)

        # Output projection (unembedding)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Performs a forward pass through the GPT model.

        Args:
            tokens (torch.Tensor): Input token IDs of shape
                `(batch_size, sequence_length)`.

        Returns:
            torch.Tensor: Logits for each token in the vocabulary, shape
                `(batch_size, sequence_length, vocab_size)`.
        """
        # Embed tokens and positions
        x = self.embed(tokens)  # [B, T, d_model]

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)  # [B, T, d_model]

        # Final layer normalization
        x = self.ln_f(x)  # [B, T, d_model]

        # Project to vocabulary logits
        logits = self.head(x)  # [B, T, vocab_size]

        return logits


if __name__ == "__main__":
    config = GPTConfig()
    model = GPT(config)

    # Tiny batch of random tokens
    tokens = torch.randint(0, config.vocab_size, (2, 10))
    logits = model(tokens)

    print("Logits shape:", logits.shape)

