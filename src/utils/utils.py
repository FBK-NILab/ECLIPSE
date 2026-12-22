import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from tqdm import tqdm

from ..models import get_model, load_checkpoint, webgpu_device


def check_embedding_params(chunk_dim, workers):
    if chunk_dim < 1:
        raise ValueError(f'chunk_dim must be a positive integer, got {chunk_dim}')
    if workers is not None and workers < 1:
        raise ValueError(f'workers must be a positive integer, got {workers}')


def check_streamlines(streamlines):
    if len(streamlines) == 0:
        return
    data = getattr(streamlines, '_data', None)
    if (
        isinstance(data, np.ndarray)
        and isinstance(getattr(streamlines, '_offsets', None), np.ndarray)
        and isinstance(getattr(streamlines, '_lengths', None), np.ndarray)
    ):
        if data.ndim == 2 and data.shape[1] == 3:
            return
    elif isinstance(streamlines, np.ndarray) and streamlines.ndim == 3 and streamlines.shape[2] == 3:
        return
    for i, line in enumerate(streamlines):
        shape = np.shape(line)
        if len(shape) != 2 or shape[1] != 3:
            raise ValueError(f'Each streamline must have shape (n_points, 3), streamline {i} has shape {shape}')


BACKENDS = ('webgpu', 'torch')


def load_model(checkpoint_path, use_gpu, cuda, verbose, backend='webgpu'):
    """Load ECLIPSE with the chosen backend.

    backend is 'webgpu' (no PyTorch needed: WebGPU on the GPU, NumPy on the CPU) or
    'torch' (the original PyTorch model: CUDA on the GPU, PyTorch on the CPU; needs
    torch and torch_geometric).
    """
    if backend not in BACKENDS:
        raise ValueError(f'Unknown backend {backend}, choose one among {BACKENDS}')
    model_config = {
        'input_size': 3,
        'hidden_dims_ec': [64, 64, 64],
        'hidden_dims_dec': [128],
        'embedding_size': 32,
        'aggr': 'max',
        'batch_norm': True,
        'activation': 'relu'
    }

    if backend == 'torch':
        try:
            from ..models.ECLIPSE_torch import load_torch_model  # imported here so PyTorch stays optional
        except ImportError as e:
            raise ImportError('The torch backend needs torch and torch_geometric: '
                              'pip install torch torch_geometric') from e
        eclipse = load_torch_model(model_config, checkpoint_path, cuda if use_gpu else None)
        if verbose:
            print('Model state dict loaded')
            if eclipse.on_gpu:
                import torch
                print(f'Running on {torch.cuda.get_device_name(eclipse.device)} (PyTorch, CUDA)')
        return eclipse

    state_dict = load_checkpoint(checkpoint_path)['model']
    device = webgpu_device(cuda) if use_gpu else None
    eclipse = get_model(model_config, state_dict, device=device)

    if verbose:
        print('Model state dict loaded')
        if device is not None:
            print(f'Running on {device.adapter.info["device"]} ({device.adapter.info["backend_type"]})')

    return eclipse


def embed_streamlines(eclipse, streamlines, chunk_dim=10000, verbose=False, workers=None):
    """Embed a list of streamlines (each an (N_points, 3) array) with ECLIPSE.

    eclipse is the model returned by load_model, with either backend.
    Chunks are embedded in parallel threads only when workers > 1 and the model is on CPU.
    Returns an np.ndarray of shape (n_streamlines, embedding_size), in the same order as the input.
    """
    n_streamlines = len(streamlines)
    if n_streamlines == 0:
        return np.empty((0, eclipse.embedding_size), dtype=np.float32)

    chunks = math.ceil(n_streamlines / chunk_dim)
    data_chunks = [streamlines[i * chunk_dim:(i + 1) * chunk_dim] for i in range(chunks)]
    desc = f'Embedding data chunks (each chunk is {chunk_dim} streamlines)'

    parallel = workers is not None and workers > 1 and not eclipse.on_gpu
    if not parallel:
        iterator = tqdm(data_chunks, desc=desc, dynamic_ncols=True) if verbose else data_chunks
        embeddings = [eclipse.embed(chunk) for chunk in iterator]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = executor.map(eclipse.embed, data_chunks)  # keeps the chunk order
            if verbose:
                results = tqdm(results, total=chunks, desc=desc, dynamic_ncols=True)
            embeddings = list(results)

    return np.concatenate(embeddings, axis=0)
