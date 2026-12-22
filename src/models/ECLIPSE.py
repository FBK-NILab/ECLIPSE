"""ECLIPSE inference with WebGPU compute shaders, without PyTorch or CUDA.

WebGPU runs on Vulkan (Linux, Windows), Metal (macOS) and Direct3D 12 (Windows),
so any recent GPU can be used. When no GPU is requested the same computation runs
on the CPU with NumPy.

The model is a graph autoencoder whose graph is the chain of points of each
streamline: node i is connected to i - 1 and i + 1 of the same streamline. Every
EdgeConv computes for node i

    x'_i = aggr_{j in {i-1, i+1}} MLP([x_i, x_j - x_i])

The first linear layer of each MLP is split as W [x_i, x_j - x_i] = (Wa - Wb) x_i
+ Wb x_j, so it runs once per node instead of once per edge. In evaluation mode
each BatchNorm is folded into a per-channel scale and shift applied after the
activation. As in meshnet_webgpu.py, every layer is one compute dispatch whose
threads keep 16 output channels of their rows in four vec4 registers, so each
weight vector is loaded once for all the rows of a thread.
"""

import math
import struct
from collections import namedtuple

import numpy as np

try:
    import wgpu
    have_wgpu = True
except ImportError:  # the CPU path does not need it
    wgpu = None
    have_wgpu = False

WORKGROUP_SIZE = 64
BLOCK = 16  # output channels computed by each thread
MAX_GROUPS = 65535
BN_EPS = 1e-5
LEAKY_SLOPE = 0.2
DEFAULT_MAX_NODES = 1 << 17

_ACTIVATIONS = ('relu', 'leakyrelu', 'gelu', None)
_AGGREGATIONS = ('max', 'mean', 'add', 'sum')

# Linear layer followed by the activation (if any) and the folded BatchNorm.
Dense = namedtuple('Dense', ['weight', 'bias', 'scale', 'shift'])


# ----------------------------------------------------------------------------- activations

def _erf(x):
    """Abramowitz and Stegun 7.1.26, max absolute error 1.5e-7 (same as the shaders)."""
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return np.sign(x) * (1.0 - p * np.exp(-a * a))


def _activate_np(x, activation):
    if activation == 'relu':
        return np.maximum(x, 0)
    if activation == 'leakyrelu':
        return np.where(x >= 0, x, LEAKY_SLOPE * x)
    if activation == 'gelu':
        return (0.5 * x * (1.0 + _erf(x * np.float32(1 / math.sqrt(2))))).astype(np.float32)
    return x


def _activation_wgsl(activation):
    if activation == 'relu':
        body = 'return max(v, 0.0);'
    elif activation == 'leakyrelu':
        body = f'return select({LEAKY_SLOPE} * v, v, v >= 0.0);'
    elif activation == 'gelu':
        body = (
            'let x = v * 0.70710678;\n'
            '  let a = abs(x);\n'
            '  let t = 1.0 / (1.0 + 0.3275911 * a);\n'
            '  let p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));\n'
            '  let e = sign(x) * (1.0 - p * exp(-a * a));\n'
            '  return 0.5 * v * (1.0 + e);'
        )
    else:
        body = 'return v;'
    return (
        f'fn act(v : f32) -> f32 {{\n  {body}\n}}\n'
        'fn act4(v : vec4<f32>) -> vec4<f32> {\n'
        '  return vec4<f32>(act(v.x), act(v.y), act(v.z), act(v.w));\n'
        '}\n'
    )


# ----------------------------------------------------------------------------- shaders

_HEADER = f"""
struct Params {{ n_nodes : u32, n_lines : u32, pad0 : u32, pad1 : u32 }};
@group(0) @binding(0) var<uniform> params : Params;
fn thread_index(wid : vec3<u32>, nwg : vec3<u32>, lid : u32) -> u32 {{
  return (wid.y * nwg.x + wid.x) * {WORKGROUP_SIZE}u + lid;
}}
"""

_ENTRY = (
    f'@compute @workgroup_size({WORKGROUP_SIZE}, 1, 1)\n'
    'fn main(@builtin(workgroup_id) wid : vec3<u32>,\n'
    '        @builtin(num_workgroups) nwg : vec3<u32>,\n'
    '        @builtin(local_invocation_index) lid : u32) {\n'
)


def _neighbours():
    """WGSL computing the two neighbours of node i and whether they exist."""
    return (
        '  let flags = nbr[i];\n'
        '  let v0 = (flags & 1u) != 0u;\n'
        '  let v1 = (flags & 2u) != 0u;\n'
        '  let j0 = select(i, i - 1u, v0);\n'
        '  let j1 = select(i, i + 1u, v1);\n'
    )


def _combine(aggr, y0, y1, zero):
    """WGSL expression aggregating the messages y0 (from i - 1) and y1 (from i + 1).

    A node without neighbours (a streamline of one point) gets zeros, as in PyG.
    """
    if aggr == 'max':
        return f'select(select({zero}, {y1}, v1), select({y0}, max({y0}, {y1}), v1), v0)'
    total = f'(select({zero}, {y0}, v0) + select({zero}, {y1}, v1))'
    if aggr == 'mean':
        return f'{total} / max(f32(u32(v0) + u32(v1)), 1.0)'
    return total


def _linear_source(cin, cout, *, activation, in_mode, out_mode, aggr='max',
                   in_stride=None, in_offset=0, out_stride=None, out_offset=0, pair_activation=None):
    """WGSL of a linear layer, followed by the activation and the folded BatchNorm.

    One thread per node and per block of 16 output channels (workgroup z).

    in_mode:
        'node': the row of node i of src, at columns [in_offset, in_offset + cin).
        'edge': the two edge rows 2i and 2i + 1 of src (each of cin channels).
        'pair': the two edges of node i, computed from the output of a split first layer
                (ab rows of 2 * cin channels: [(Wa - Wb) x_i + b, Wb x_i]), followed by its
                activation and BatchNorm (scale and shift in `prev`).
    out_mode:
        'node': store the row of node i at columns [out_offset, out_offset + cout).
        'edge': store the two edge rows (each of cout channels).
        'aggr': aggregate the two edges and store the row of node i.
    """
    rows = 1 if in_mode == 'node' else 2
    coutp = BLOCK * -(-cout // BLOCK)
    tail = cin * coutp // 4  # bias, scale and shift follow the weights
    in_stride = in_stride if in_stride is not None else (2 * cin if in_mode == 'pair' else cin)
    out_stride = out_stride if out_stride is not None else cout
    needs_nbr = in_mode == 'pair' or out_mode == 'aggr'

    lines = [_HEADER, _activation_wgsl(activation)]
    if in_mode == 'pair':
        lines.append(_activation_wgsl(pair_activation).replace('fn act', 'fn pact'))
    lines += [
        '@group(0) @binding(1) var<storage, read> src : array<f32>;',
        '@group(0) @binding(2) var<storage, read> wts : array<vec4<f32>>;',
        '@group(0) @binding(3) var<storage, read_write> dst : array<f32>;',
    ]
    if needs_nbr:
        lines.append('@group(0) @binding(4) var<storage, read> nbr : array<u32>;')
    if in_mode == 'pair':
        lines.append('@group(0) @binding(5) var<storage, read> prev : array<f32>;')
    lines += [
        _ENTRY,
        '  let i = thread_index(wid, nwg, lid);',
        '  if (i >= params.n_nodes) { return; }',
        '  let ob = wid.z;',
    ]
    if needs_nbr:
        lines.append(_neighbours())
    lines += [f'  var a{r}{n} = vec4<f32>(0.0);' for r in range(rows) for n in range(4)]
    lines.append(f'  for (var c : u32 = 0u; c < {cin}u; c++) {{')
    if in_mode == 'node':
        lines.append(f'    let x0 = src[i * {in_stride}u + {in_offset}u + c];')
    elif in_mode == 'edge':
        lines += [f'    let x{r} = src[(2u * i + {r}u) * {in_stride}u + c];' for r in range(rows)]
    else:
        lines.append(f'    let a = src[i * {in_stride}u + c];')
        lines += [
            f'    let x{r} = pact(a + src[j{r} * {in_stride}u + {cin}u + c]) * prev[c] + prev[{cin}u + c];'
            for r in range(rows)
        ]
    lines.append(f'    let wq = c * {coutp // 4}u + ob * 4u;')
    lines += [f'    let w{n} = wts[wq + {n}u];' for n in range(4)]
    lines += [f'    a{r}{n} = fma(w{n}, vec4<f32>(x{r}), a{r}{n});' for r in range(rows) for n in range(4)]
    lines.append('  }')
    for n in range(4):
        q = f'ob * 4u + {n}u'
        lines.append(f'  let b{n} = wts[{tail}u + {q}];')
        lines.append(f'  let s{n} = wts[{tail + coutp // 4}u + {q}];')
        lines.append(f'  let t{n} = wts[{tail + 2 * coutp // 4}u + {q}];')
        lines += [f'  let y{r}{n} = act4(a{r}{n} + b{n}) * s{n} + t{n};' for r in range(rows)]

    if out_mode == 'aggr':
        lines += [f'  let o0{n} = {_combine(aggr, f"y0{n}", f"y1{n}", "vec4<f32>(0.0)")};' for n in range(4)]
        stores = [('o0', f'i * {out_stride}u + {out_offset}u')]
    elif out_mode == 'edge':
        stores = [(f'y{r}', f'(2u * i + {r}u) * {out_stride}u + {out_offset}u') for r in range(rows)]
    else:
        stores = [('y0', f'i * {out_stride}u + {out_offset}u')]
    lines.append(f'  let cb = ob * {BLOCK}u;')
    for name, base in stores:
        for n in range(4):
            for k, comp in enumerate('xyzw'):
                store = f'dst[{base} + cb + {4 * n + k}u] = {name}{n}.{comp};'
                if cout % BLOCK:
                    store = f'if (cb + {4 * n + k}u < {cout}u) {{ {store} }}'
                lines.append('  ' + store)
    lines.append('}')
    return '\n'.join(lines)


def _pair_source(channels, *, activation, aggr, out_stride, out_offset):
    """WGSL of an EdgeConv whose MLP has a single layer, from the output of its split layer."""
    stride = 2 * channels
    return '\n'.join([
        _HEADER,
        _activation_wgsl(activation),
        '@group(0) @binding(1) var<storage, read> src : array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> dst : array<f32>;',
        '@group(0) @binding(4) var<storage, read> nbr : array<u32>;',
        '@group(0) @binding(5) var<storage, read> prev : array<f32>;',
        _ENTRY,
        '  let i = thread_index(wid, nwg, lid);',
        '  if (i >= params.n_nodes) { return; }',
        _neighbours(),
        f'  for (var c : u32 = 0u; c < {channels}u; c++) {{',
        f'    let a = src[i * {stride}u + c];',
        f'    let y0 = act(a + src[j0 * {stride}u + {channels}u + c]) * prev[c] + prev[{channels}u + c];',
        f'    let y1 = act(a + src[j1 * {stride}u + {channels}u + c]) * prev[c] + prev[{channels}u + c];',
        f'    dst[i * {out_stride}u + {out_offset}u + c] = {_combine(aggr, "y0", "y1", "0.0")};',
        '  }',
        '}',
    ])


def _pool_source(channels):
    """WGSL of the mean of the node features of each streamline (one thread per streamline and channel)."""
    return '\n'.join([
        _HEADER,
        '@group(0) @binding(1) var<storage, read> src : array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> dst : array<f32>;',
        '@group(0) @binding(6) var<storage, read> offsets : array<u32>;',
        _ENTRY,
        '  let t = thread_index(wid, nwg, lid);',
        f'  let s = t / {channels}u;',
        f'  let c = t % {channels}u;',
        '  if (s >= params.n_lines) { return; }',
        '  let start = offsets[s];',
        '  let end = offsets[s + 1u];',
        '  var total : f32 = 0.0;',
        f'  for (var n : u32 = start; n < end; n++) {{ total += src[n * {channels}u + c]; }}',
        f'  dst[s * {channels}u + c] = total / f32(max(end - start, 1u));',
        '}',
    ])


# ----------------------------------------------------------------------------- devices

def list_webgpu_adapters():
    """Hardware WebGPU adapters, discrete GPUs first. The index of an adapter in this
    list is the GPU index accepted by ``webgpu_device``."""
    if not have_wgpu:
        return []
    adapters = [a for a in wgpu.gpu.enumerate_adapters_sync() if a.info.get('adapter_type') != 'CPU']
    native = [a for a in adapters if a.info.get('backend_type') != 'OpenGL']
    adapters = native or adapters  # the same GPU is often listed again through OpenGL
    order = {'DiscreteGPU': 0, 'IntegratedGPU': 1}
    return sorted(adapters, key=lambda a: order.get(a.info.get('adapter_type'), 2))


def webgpu_device(index=None, *, allow_software=False):
    """Request a WebGPU device.

    Parameters
    ----------
    index : int, optional
        Index of the GPU in ``list_webgpu_adapters()``. By default the most powerful GPU.
    allow_software : bool, optional
        Whether to accept a software implementation running on the CPU, such as
        llvmpipe, when no GPU is found. Only useful for testing.

    Returns
    -------
    wgpu.GPUDevice
    """
    if not have_wgpu:
        raise RuntimeError('The wgpu package is required to run ECLIPSE on the GPU: pip install wgpu')
    if index is None:
        adapter = wgpu.gpu.request_adapter_sync(power_preference='high-performance')
        if adapter is not None and adapter.info.get('adapter_type') == 'CPU' and not allow_software:
            adapter = None
    else:
        adapters = list_webgpu_adapters()
        if not 0 <= index < len(adapters):
            names = ', '.join(f'{i}: {a.info["device"]}' for i, a in enumerate(adapters)) or 'none'
            raise ValueError(f'GPU {index} not found. Available GPUs are {names}')
        adapter = adapters[index]
    if adapter is None:
        raise RuntimeError('No WebGPU compatible GPU was found')
    limits = {name: adapter.limits[name] for name in ('max-storage-buffer-binding-size', 'max-buffer-size')}
    return adapter.request_device_sync(required_limits=limits)


# ----------------------------------------------------------------------------- graph helpers

def _is_array_sequence(streamlines):
    return (
        isinstance(getattr(streamlines, '_data', None), np.ndarray)
        and isinstance(getattr(streamlines, '_offsets', None), np.ndarray)
        and isinstance(getattr(streamlines, '_lengths', None), np.ndarray)
    )


def _contiguous_slice(streamlines, start, end, lengths, n_nodes):
    data = streamlines._data
    if data.ndim != 2 or data.shape[1] != 3:
        return None
    sub_offsets = streamlines._offsets[start:end]
    if len(sub_offsets) > 1 and not np.all(sub_offsets[1:] == sub_offsets[:-1] + lengths[:-1]):
        return None
    p0 = int(sub_offsets[0])
    p1 = int(sub_offsets[-1] + lengths[-1])
    if 0 <= p0 <= p1 <= len(data) and (p1 - p0) == n_nodes:
        return np.ascontiguousarray(data[p0:p1], dtype=np.float32)
    return None


def _graph(streamlines, start=0, end=None):
    """Concatenated points, neighbour flags and per-streamline node offsets."""
    if end is None:
        end = len(streamlines)

    if isinstance(streamlines, np.ndarray) and streamlines.ndim == 3 and streamlines.shape[2] == 3:
        sub = streamlines[start:end]
        n_lines, n_pts, _ = sub.shape
        lengths = np.full(n_lines, n_pts, dtype=np.int64)
        offsets = np.arange(n_lines + 1, dtype=np.int64) * n_pts
        n_nodes = int(offsets[-1])
        points = (
            np.ascontiguousarray(sub, dtype=np.float32).reshape(-1, 3)
            if n_nodes else np.empty((0, 3), dtype=np.float32)
        )
    else:
        is_seq = _is_array_sequence(streamlines)
        if is_seq:
            lengths = np.asarray(streamlines._lengths[start:end], dtype=np.int64)
        else:
            sub = streamlines if (start == 0 and end == len(streamlines)) else streamlines[start:end]
            lengths = np.array([len(line) for line in sub], dtype=np.int64)

        offsets = np.empty(len(lengths) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(lengths, out=offsets[1:])
        n_nodes = int(offsets[-1])

        if n_nodes == 0:
            points = np.empty((0, 3), dtype=np.float32)
        else:
            points = _contiguous_slice(streamlines, start, end, lengths, n_nodes) if is_seq else None
            if points is None:
                items = (streamlines[i] for i in range(start, end)) if is_seq else sub
                points = np.ascontiguousarray(
                    np.concatenate([np.asarray(line, dtype=np.float32).reshape(-1, 3) for line in items]),
                    dtype=np.float32,
                )

    flags = np.full(n_nodes, 3, dtype=np.uint32)
    if n_nodes:
        if lengths.min() > 0:
            flags[offsets[:-1]] &= np.uint32(2)
            flags[offsets[1:] - 1] &= np.uint32(1)
        else:
            nonempty = lengths > 0
            flags[offsets[:-1][nonempty]] &= np.uint32(2)
            flags[offsets[1:][nonempty] - 1] &= np.uint32(1)
    return points, flags, offsets


# ----------------------------------------------------------------------------- model

class ECLIPSE:
    """ECLIPSE in evaluation mode, on a WebGPU device or on the CPU with NumPy.

    Parameters
    ----------
    state_dict : dict of str to np.ndarray
        Weights of the PyTorch model, see ``src.models.checkpoint.load_checkpoint``.
    device : wgpu.GPUDevice, optional
        Device to run on, see ``webgpu_device``. With None the model runs on the CPU.
    max_nodes : int, optional
        Maximum number of points processed in a single GPU pass. Larger chunks are split
        (on whole streamlines), so the GPU memory used does not depend on ``chunk_dim``.
    The other parameters are the ones of the PyTorch model.
    """

    def __init__(self, state_dict, input_size=3, aggr='max', embedding_size=32, hidden_dims_ec=None,
                 hidden_dims_dec=None, batch_norm=True, activation='relu', device=None,
                 max_nodes=DEFAULT_MAX_NODES, **kwargs):
        if hidden_dims_ec is None:
            hidden_dims_ec = [64, 64, 64]
        if hidden_dims_dec is None:
            hidden_dims_dec = [128]
        activation = activation.lower() if activation else None
        if activation not in _ACTIVATIONS:
            raise ValueError(f'Unsupported activation {activation}, choose one among {_ACTIVATIONS[:-1]}')
        if aggr not in _AGGREGATIONS:
            raise ValueError(f'Unsupported aggregation {aggr}, choose one among {_AGGREGATIONS}')

        self.input_size = input_size
        self.aggr = 'add' if aggr == 'sum' else aggr
        self.embedding_size = embedding_size
        self.hidden_dims_ec = hidden_dims_ec
        self.hidden_dims_dec = hidden_dims_dec
        self.batch_norm = batch_norm
        self.activation = activation

        # Same layer sizes as the PyTorch model
        enc_ec = [2 * input_size] + hidden_dims_ec
        enc_dec = [enc_ec[-1] * 2] + hidden_dims_dec
        dec_dec = [(enc_ec[-1] + enc_dec[-1]) * 2] + hidden_dims_dec[::-1] + [enc_ec[-1]]
        dec_ec = [2 * dec_dec[-1]] + hidden_dims_ec[:-1:-1] + [input_size]
        latent = hidden_dims_ec[-1] + hidden_dims_dec[-1]

        sd = {k: np.asarray(v, dtype=np.float32) for k, v in state_dict.items() if not k.endswith('num_batches_tracked')}
        self.conv1 = self._mlp(sd, 'conv1.nn', enc_ec)
        self.conv2 = self._mlp(sd, 'conv2.nn', enc_dec)
        self.lin1 = self._mlp(sd, 'lin1', [latent, embedding_size], batch_norm=True)
        self.lin2 = self._mlp(sd, 'lin2', [embedding_size, latent], batch_norm=True)
        self.conv3 = self._mlp(sd, 'conv3.nn', dec_dec)
        self.conv4 = self._mlp(sd, 'conv4.nn', dec_ec)
        if sd:
            raise KeyError(f'Unexpected keys in the state dict: {sorted(sd)}')

        self.device = device
        self.max_nodes = max_nodes
        if device is not None:
            self._init_gpu()

    def _mlp(self, sd, prefix, channels, batch_norm=None):
        """Pop the layers of an MLP from the state dict, folding the BatchNorms."""
        batch_norm = self.batch_norm if batch_norm is None else batch_norm
        bn_index = 2 if self.activation is not None else 1
        layers = []
        for i in range(1, len(channels)):
            p = f'{prefix}.{i - 1}'
            weight, bias = sd.pop(f'{p}.0.weight'), sd.pop(f'{p}.0.bias')
            if weight.shape != (channels[i], channels[i - 1]):
                raise ValueError(f'{p}.0.weight has shape {weight.shape}, expected {(channels[i], channels[i - 1])}')
            if batch_norm:
                q = f'{p}.{bn_index}'
                gamma, beta = sd.pop(f'{q}.weight'), sd.pop(f'{q}.bias')
                mean, var = sd.pop(f'{q}.running_mean'), sd.pop(f'{q}.running_var')
                scale = (gamma / np.sqrt(var + BN_EPS)).astype(np.float32)
                shift = (beta - mean * scale).astype(np.float32)
            else:
                scale = np.ones(channels[i], np.float32)
                shift = np.zeros(channels[i], np.float32)
            layers.append(Dense(weight, bias, scale, shift))
        return layers

    # ------------------------------------------------------------------------- public API

    @property
    def on_gpu(self):
        return self.device is not None

    def embed(self, streamlines):
        """Embed each streamline (an array of shape (n_points, 3)).

        Returns an np.ndarray of shape (n_streamlines, embedding_size).
        """
        if len(streamlines) == 0:
            return np.empty((0, self.embedding_size), dtype=np.float32)
        if self.device is None:
            return self._embed_cpu(*_graph(streamlines))
        return self._run_gpu(streamlines, self._embed_program, per_line=True)

    def forward(self, streamlines):
        """Reconstruct the points of the streamlines.

        Returns an np.ndarray of shape (total number of points, input_size), with the
        points of all the streamlines concatenated in order.
        """
        if len(streamlines) == 0:
            return np.empty((0, self.input_size), dtype=np.float32)
        if self.device is None:
            return self._forward_cpu(*_graph(streamlines))
        return self._run_gpu(streamlines, self._forward_program, per_line=False)

    __call__ = forward

    # ------------------------------------------------------------------------- CPU

    def _dense_np(self, x, layer):
        return _activate_np(x @ layer.weight.T + layer.bias, self.activation) * layer.scale + layer.shift

    def _edgeconv_np(self, x, layers, flags):
        first = layers[0]
        cin = x.shape[1]
        wa, wb = first.weight[:, :cin], first.weight[:, cin:]
        a = x @ (wa - wb).T + first.bias
        b = x @ wb.T
        index = np.arange(len(x))
        valid = [(flags & 1) != 0, (flags & 2) != 0]
        messages = []
        for side, j in enumerate((np.where(valid[0], index - 1, index), np.where(valid[1], index + 1, index))):
            h = _activate_np(a + b[j], self.activation) * first.scale + first.shift
            for layer in layers[1:]:
                h = self._dense_np(h, layer)
            messages.append(h)
        v0, v1 = valid[0][:, None], valid[1][:, None]
        y0, y1 = messages
        if self.aggr == 'max':
            return np.where(v0, np.where(v1, np.maximum(y0, y1), y0), np.where(v1, y1, 0)).astype(np.float32)
        total = np.where(v0, y0, 0) + np.where(v1, y1, 0)
        if self.aggr == 'mean':
            total = total / np.maximum(v0.astype(np.float32) + v1, 1)
        return total.astype(np.float32)

    def _encode_np(self, points, flags):
        x1 = self._edgeconv_np(points, self.conv1, flags)
        x2 = self._edgeconv_np(x1, self.conv2, flags)
        return self._dense_np(np.concatenate([x1, x2], axis=1), self.lin1[0])

    def _embed_cpu(self, points, flags, offsets):
        nodes = self._encode_np(points, flags)
        lengths = np.diff(offsets)
        sums = np.add.reduceat(np.concatenate([nodes, np.zeros((1, nodes.shape[1]), np.float32)]),
                               np.minimum(offsets[:-1], len(nodes)), axis=0)
        sums[lengths == 0] = 0
        return (sums / np.maximum(lengths, 1)[:, None]).astype(np.float32)

    def _forward_cpu(self, points, flags, offsets):
        emb = self._encode_np(points, flags)
        rev = self._dense_np(emb, self.lin2[0])
        rec = self._edgeconv_np(rev, self.conv3, flags)
        return self._edgeconv_np(rec, self.conv4, flags)

    # ------------------------------------------------------------------------- GPU setup

    def _init_gpu(self):
        device = self.device
        usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        self._pipelines = {}
        self._const = {}

        def constant(name, data):
            self._const[name] = device.create_buffer_with_data(
                data=np.ascontiguousarray(data, dtype=np.float32).tobytes(), usage=usage)

        def pack(weight, bias, scale, shift):
            cout, cin = weight.shape
            coutp = BLOCK * -(-cout // BLOCK)
            wt = np.zeros((cin, coutp), np.float32)
            wt[:, :cout] = weight.T
            tail = np.zeros((3, coutp), np.float32)
            tail[0, :cout], tail[1, :cout], tail[2, :cout] = bias, scale, shift
            tail[1, cout:] = 1
            return np.concatenate([wt.ravel(), tail.ravel()])

        for name in ('conv1', 'conv2', 'lin1', 'lin2', 'conv3', 'conv4'):
            layers = getattr(self, name)
            if name.startswith('conv'):
                # Split first layer: rows [(Wa - Wb) x_i + b, Wb x_i], activation and BN applied per edge
                first = layers[0]
                cout, cin2 = first.weight.shape
                wa, wb = first.weight[:, :cin2 // 2], first.weight[:, cin2 // 2:]
                constant(f'{name}.split', pack(np.concatenate([wa - wb, wb]),
                                               np.concatenate([first.bias, np.zeros(cout, np.float32)]),
                                               np.ones(2 * cout, np.float32), np.zeros(2 * cout, np.float32)))
                constant(f'{name}.prev', np.concatenate([first.scale, first.shift]))
            for i, layer in enumerate(layers):
                if not (name.startswith('conv') and i == 0):
                    constant(f'{name}.{i}', pack(*layer))

        x1 = self.conv1[-1].weight.shape[0]
        x2 = self.conv2[-1].weight.shape[0]
        latent = x1 + x2
        convs = (self.conv1, self.conv2, self.conv3, self.conv4)
        edge_width = 2 * max([l.weight.shape[0] for conv in convs for l in conv[:-1]], default=0)
        self._widths = {  # floats per node (or per streamline for 'pooled')
            'points': self.input_size,
            'ab': 2 * max(conv[0].weight.shape[0] for conv in convs),
            'edges0': edge_width,
            'edges1': edge_width,
            'latent': latent,
            'emb': self.embedding_size,
            'rev': latent,
            'x3': self.conv3[-1].weight.shape[0],
            'rec': self.input_size,
        }
        self._embed_program = self._edgeconv_ops('conv1', 'points', self.input_size, 0, 'latent', latent, 0)
        self._embed_program += self._edgeconv_ops('conv2', 'latent', latent, 0, 'latent', latent, x1)
        self._embed_program += [self._linear_op('lin1.0', self.lin1[0], 'latent', 'emb', 'node', 'node')]
        encoder = list(self._embed_program)
        self._embed_program.append(self._op(_pool_source(self.embedding_size), {1: 'emb', 3: 'pooled', 6: 'offsets'},
                                            threads=('lines', self.embedding_size)))
        dec_in = self.conv3[-1].weight.shape[0]
        self._forward_program = encoder + [self._linear_op('lin2.0', self.lin2[0], 'emb', 'rev', 'node', 'node')]
        self._forward_program += self._edgeconv_ops('conv3', 'rev', latent, 0, 'x3', dec_in, 0)
        self._forward_program += self._edgeconv_ops('conv4', 'x3', dec_in, 0, 'rec', self.input_size, 0)

        limit = min(device.limits['max-storage-buffer-binding-size'], device.limits['max-buffer-size'])
        widest = max(max(self._widths.values()), 1)
        self._node_limit = max(1, min(self.max_nodes, limit // (4 * widest)))
        self._capacity = (0, 0)
        self._buffers = {}
        self._groups = {}

    def _op(self, source, bindings, threads=('nodes', 1), z=1):
        if source not in self._pipelines:
            module = self.device.create_shader_module(code=source)
            self._pipelines[source] = self.device.create_compute_pipeline(
                layout='auto', compute={'module': module, 'entry_point': 'main'})
        return {'pipeline': self._pipelines[source], 'bindings': bindings, 'threads': threads, 'z': z}

    def _linear_op(self, weights, layer, src, dst, in_mode, out_mode, *, in_stride=None, in_offset=0,
                   out_stride=None, out_offset=0, pair_prev=None, cin=None):
        cout, layer_cin = layer.weight.shape
        cin = cin or layer_cin
        source = _linear_source(cin, cout, activation=self.activation if not weights.endswith('.split') else None,
                                in_mode=in_mode, out_mode=out_mode, aggr=self.aggr,
                                in_stride=in_stride if in_stride is not None else (self._widths[src] if in_mode == 'node' else None),
                                in_offset=in_offset,
                                out_stride=out_stride if out_stride is not None else (self._widths[dst] if out_mode != 'edge' else None),
                                out_offset=out_offset, pair_activation=self.activation)
        bindings = {1: src, 2: weights, 3: dst}
        if in_mode == 'pair' or out_mode == 'aggr':
            bindings[4] = 'nbr'
        if in_mode == 'pair':
            bindings[5] = pair_prev
        return self._op(source, bindings, z=-(-cout // BLOCK))

    def _edgeconv_ops(self, name, src, src_stride, src_offset, dst, dst_stride, dst_offset):
        layers = getattr(self, name)
        first = layers[0]
        cout, cin2 = first.weight.shape
        split = Dense(np.zeros((2 * cout, cin2 // 2), np.float32), None, None, None)
        ops = [self._linear_op(f'{name}.split', split, src, 'ab', 'node', 'node',
                               in_stride=src_stride, in_offset=src_offset, out_stride=2 * cout)]
        if len(layers) == 1:
            source = _pair_source(cout, activation=self.activation, aggr=self.aggr,
                                  out_stride=dst_stride, out_offset=dst_offset)
            ops.append(self._op(source, {1: 'ab', 3: dst, 4: 'nbr', 5: f'{name}.prev'}))
            return ops
        current = 'ab'
        for i, layer in enumerate(layers[1:], start=1):
            last = i == len(layers) - 1
            out = dst if last else f'edges{i % 2}'
            ops.append(self._linear_op(f'{name}.{i}', layer, current, out,
                                       'pair' if i == 1 else 'edge', 'aggr' if last else 'edge',
                                       out_stride=dst_stride if last else None, out_offset=dst_offset if last else 0,
                                       pair_prev=f'{name}.prev'))
            current = out
        return ops

    # ------------------------------------------------------------------------- GPU run

    def _ensure_capacity(self, n_nodes, n_lines):
        if n_nodes <= self._capacity[0] and n_lines <= self._capacity[1]:
            return
        for buffer in self._buffers.values():
            buffer.destroy()
        n_nodes = max(n_nodes, self._capacity[0])
        n_lines = max(n_lines, self._capacity[1])
        storage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
        sizes = {name: 4 * width * n_nodes for name, width in self._widths.items()}
        sizes['nbr'] = 4 * n_nodes
        sizes['offsets'] = 4 * (n_lines + 1)
        sizes['pooled'] = 4 * self.embedding_size * n_lines
        self._buffers = {name: self.device.create_buffer(size=max(size, 16), usage=storage)
                         for name, size in sizes.items()}
        self._buffers['params'] = self.device.create_buffer(
            size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self._groups = {}
        self._capacity = (n_nodes, n_lines)

    def _bind_group(self, op):
        key = id(op)
        if key not in self._groups:
            entries = [{'binding': 0, 'resource': {'buffer': self._buffers['params']}}]
            for binding, name in sorted(op['bindings'].items()):
                buffer = self._const[name] if name in self._const else self._buffers[name]
                entries.append({'binding': binding, 'resource': {'buffer': buffer}})
            self._groups[key] = self.device.create_bind_group(
                layout=op['pipeline'].get_bind_group_layout(0), entries=entries)
        return self._groups[key]

    @staticmethod
    def _workgroups(threads):
        groups = max(1, -(-threads // WORKGROUP_SIZE))
        x = min(groups, MAX_GROUPS)
        return x, -(-groups // x)

    def _batches(self, streamlines):
        """Split the streamlines in consecutive batches of at most _node_limit points."""
        n_lines = len(streamlines)
        if n_lines == 0:
            yield 0, 0
            return
        if isinstance(streamlines, np.ndarray) and streamlines.ndim == 3:
            n_pts = streamlines.shape[1]
            step = max(1, self._node_limit // n_pts) if n_pts > 0 else n_lines
            for start in range(0, n_lines, step):
                yield start, min(start + step, n_lines)
            return
        if _is_array_sequence(streamlines):
            cum = np.cumsum(np.asarray(streamlines._lengths, dtype=np.int64))
            limit = self._node_limit
            start = 0
            while start < n_lines:
                base = int(cum[start - 1]) if start else 0
                end = int(np.searchsorted(cum, base + limit, side='right'))
                if end <= start:
                    end = start + 1
                yield start, end
                start = end
            return

        start, nodes = 0, 0
        for i, line in enumerate(streamlines):
            n = len(line)
            if nodes and nodes + n > self._node_limit:
                yield start, i
                start, nodes = i, 0
            nodes += n
        yield start, len(streamlines)

    def _run_gpu(self, streamlines, program, per_line):
        device = self.device
        results = []
        for start, end in self._batches(streamlines):
            points, flags, offsets = _graph(streamlines, start, end)
            n_nodes, n_lines = len(points), end - start
            if n_nodes == 0:
                width = self.embedding_size if per_line else self.input_size
                results.append(np.zeros((n_lines if per_line else 0, width), np.float32))
                continue
            self._ensure_capacity(n_nodes, n_lines)
            queue = device.queue
            queue.write_buffer(self._buffers['params'], 0, struct.pack('IIII', n_nodes, n_lines, 0, 0))
            queue.write_buffer(self._buffers['points'], 0, points)
            queue.write_buffer(self._buffers['nbr'], 0, flags)
            queue.write_buffer(self._buffers['offsets'], 0, offsets.astype(np.uint32))

            encoder = device.create_command_encoder()
            compute = encoder.begin_compute_pass()
            for op in program:
                unit, multiple = op['threads']
                x, y = self._workgroups((n_nodes if unit == 'nodes' else n_lines) * multiple)
                compute.set_pipeline(op['pipeline'])
                compute.set_bind_group(0, self._bind_group(op))
                compute.dispatch_workgroups(x, y, op['z'])
            compute.end()
            device.queue.submit([encoder.finish()])

            if per_line:
                data = queue.read_buffer(self._buffers['pooled'], 0, 4 * self.embedding_size * n_lines)
                results.append(np.frombuffer(data, np.float32).reshape(n_lines, self.embedding_size).copy())
            else:
                data = queue.read_buffer(self._buffers['rec'], 0, 4 * self.input_size * n_nodes)
                results.append(np.frombuffer(data, np.float32).reshape(n_nodes, self.input_size).copy())
        return np.concatenate(results, axis=0)

    def release(self):
        """Free the GPU buffers (they are also freed when the model is garbage collected)."""
        for buffer in list(getattr(self, '_buffers', {}).values()) + list(getattr(self, '_const', {}).values()):
            buffer.destroy()
        self._buffers, self._const, self._groups = {}, {}, {}
        self._capacity = (0, 0)
