import torch

def patch_embed(image: torch.Tensor, patch_size: int,
                W_proj: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """
    Returns patch embeddings with shape (B, N, D) and the dtype of image.
    """
    batch, height, width, channel = image.shape
    grid_h, grid_w = height // patch_size, width // patch_size
    embeddings = torch.zeros(batch, grid_h * grid_w, bias.shape[0], dtype=image.dtype)
    for row in range(grid_h):
        for col in range(grid_w):
            top = row * patch_size
            left = col * patch_size
            cur = image[:, top:top+patch_size, left:left+patch_size, :].reshape(batch, -1)
            embeddings[:, row * grid_w + col] = cur @ W_proj + bias
    return embeddings