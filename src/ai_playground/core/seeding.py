""" Reproducibility Helpers """

import os
import random

import numpy as np

DEFAULT_SEED = 7 

def set_global_seed(seed: int = DEFAULT_SEED) -> int:
    """
    Function to set seeds for python and libraries.
    Returns the SEED used.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        print("Torch Import Failed - No Seed Set for torch")
        pass
    
    return seed
