import torch
import torch.nn as nn
from model import GPT
from config import GPTConfig


def main():
    """Runs a minimal GPT training loop and demonstrates token generation.

    Steps performed:
        1. Creates a GPT model on GPU (if available) or CPU.
        2. Trains the model on random token sequences using next-token prediction.
        3. Periodically prints training loss.
        4. Demonstrates autoregressive token generation from a random start sequence.

    Note:
        This is a small-scale demo with random data, intended for testing
        shapes, forward/backward passes, and generation mechanics.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Model configuration
    config = GPTConfig(
        vocab_size=100,   # small vocab for demo
        n_ctx=16,         # sequence length
        d_model=128,      # embedding dimension
        n_heads=4,        # number of attention heads
        d_head=32,        # dimension per head
        n_layers=2,       # number of transformer blocks
    )

    # Initialize model, optimizer, and loss function
    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    batch_size = 32
    steps = 200

    # ----- Training loop -----
    for step in range(steps):
        # Generate random token sequences
        tokens = torch.randint(
            0, config.vocab_size,
            (batch_size, config.n_ctx),
            device=device
        )

        # Prepare inputs and targets for next-token prediction
        inputs = tokens[:, :-1]   # [B, T-1]
        targets = tokens[:, 1:]   # [B, T-1]

        # Forward pass
        logits = model(inputs)    # [B, T-1, vocab_size]

        # Compute loss
        B, T, V = logits.shape
        loss = loss_fn(
            logits.reshape(B * T, V),
            targets.reshape(B * T)
        )

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Logging
        if step % 20 == 0:
            print(f"Step {step} | Loss {loss.item():.4f}")

    # ----- Generation test -----
    # Create a random starting sequence
    start = torch.randint(
        0, config.vocab_size,
        (1, 5),  # batch_size=1, seq_len=5
        device=device
    )

    # Generate new tokens autoregressively
    generated = model.generate(start, max_new_tokens=10)
    print("Generated tokens:", generated.tolist())


if __name__ == "__main__":
    main()
