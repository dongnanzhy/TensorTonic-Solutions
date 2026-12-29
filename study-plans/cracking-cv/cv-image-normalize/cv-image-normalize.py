import torch
def normalize_image(image: list, mean: list, std: list) -> list:
    """
    Returns the normalized H-by-W-by-C list of floats. Rounding to four decimals is optional.
    """
    mat = (torch.tensor(image) - torch.tensor(mean) ) / torch.tensor(std)
    return mat.tolist()