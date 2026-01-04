import torch
import torch.nn as nn
import torch.nn.functional as F
from config import GPTConfig
from attention import SelfAttention


class TokenEmbedding(nn.Module):
    """Token and positional embedding layer for a GPT model.

    Converts token IDs to dense vectors and adds positional embeddings
    so the model can differentiate token positions.
    """

    def __init__(self, config: GPTConfig):
        """Initializes the TokenEmbedding layer.

        Args:
            config (GPTConfig): Configuration object containing vocab size,
                context length, and embedding dimension.
        """
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.n_ctx, config.d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Forward pass to embed tokens and positions.

        Args:
            tokens (torch.Tensor): Input token IDs of shape `(batch, sequence_length)`.

        Returns:
            torch.Tensor: Combined token and position embeddings
            of shape `(batch, sequence_length, d_model)`.
        """
        B, T = tokens.shape
        tok_emb = self.token_embedding(tokens)
        pos = torch.arange(T, device=tokens.device)
        pos_emb = self.position_embedding(pos)
        return tok_emb + pos_emb


class MLP(nn.Module):
    """Feed-forward network used inside transformer blocks.

    Expands the token representation by 4x, applies a GELU activation,
    then projects back to the original embedding dimension.
    """

    def __init__(self, d_model: int):
        """Initializes the MLP block.

        Args:
            d_model (int): Dimensionality of the input embeddings.
        """
        super().__init__()
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the feed-forward network to the input.

        Args:
            x (torch.Tensor): Input tensor of shape `(batch, sequence_length, d_model)`.

        Returns:
            torch.Tensor: Output tensor of shape `(batch, sequence_length, d_model)`.
        """
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Single transformer block containing attention and MLP with residuals."""

    def __init__(self, config: GPTConfig):
        """Initializes a TransformerBlock.

        Args:
            config (GPTConfig): Configuration object containing model hyperparameters.
        """
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = SelfAttention(d_model=config.d_model, n_head=config.n_heads)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies attention and MLP with residual connections.

        Args:
            x (torch.Tensor): Input tensor of shape `(batch, sequence_length, d_model)`.

        Returns:
            torch.Tensor: Output tensor of the same shape.
        """
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    """GPT-style autoregressive transformer language model.

    Composed of:
        - Token + positional embeddings
        - Stack of TransformerBlocks
        - Final LayerNorm
        - Linear projection to vocabulary logits
    """

    def __init__(self, config: GPTConfig):
        """Initializes the GPT model.

        Args:
            config (GPTConfig): Model configuration with vocab size, context length, 
                embedding dimension, number of layers, etc.
        """
        super().__init__()
        self.config = config
        self.embed = TokenEmbedding(config)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Forward pass through the GPT model.

        Args:
            tokens (torch.Tensor): Input token IDs of shape `(batch, sequence_length)`.

        Returns:
            torch.Tensor: Logits for each token in the vocabulary,
            shape `(batch, sequence_length, vocab_size)`.
        """
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits

    @torch.no_grad()
    def generate(self, tokens: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Autoregressively generates new tokens given a prompt.

        Args:
            tokens (torch.Tensor): Input prompt token IDs, shape `(batch, seq_len)`.
            max_new_tokens (int): Number of new tokens to generate.

        Returns:
            torch.Tensor: Tensor containing the original tokens plus generated tokens,
            shape `(batch, seq_len + max_new_tokens)`.
        """
        self.eval()
        for _ in range(max_new_tokens):
            tokens_cond = tokens[:, -self.config.n_ctx:]
            logits = self(tokens_cond)
            next_logits = logits[:, -1, :]
            probs = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            tokens = torch.cat([tokens, next_token], dim=1)
        return tokens


if __name__ == "__main__":
    # Example usage
    config = GPTConfig(vocab_size=100)
    model = GPT(config)

    tokens = torch.randint(0, config.vocab_size, (2, 10))
    logits = model(tokens)

    print("Logits shape:", logits.shape)
