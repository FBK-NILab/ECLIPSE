"""Original ECLIPSE model, with PyTorch and PyTorch Geometric (CPU or CUDA).

Only imported when the 'torch' backend is chosen, so the WebGPU backend does not
need PyTorch to be installed.
"""

import torch
from torch.nn import Linear, Sequential, BatchNorm1d, LeakyReLU, ReLU, GELU
from torch_geometric.data import Data, Batch
from torch_geometric.nn import EdgeConv, global_mean_pool


_all_activations = [LeakyReLU, ReLU, GELU]
_available_activations = [item.__name__.lower() for item in _all_activations]


def get_activation(activation_name: str) -> torch.nn.Module:
    activation = None

    for item in _all_activations:
        if item.__name__.lower() == activation_name.lower():
            if activation_name.lower() == 'leakyrelu':
                activation = item(0.2)
            else:
                activation = item()

    assert activation is not None, (
        f'The activation chosen ({activation_name}) in the configuration file is not supported yet,'
        f' please choose one among {_available_activations}'
    )
    return activation


def MLP(channels, activation, batch_norm=True):
    layers = list()

    for i in range(1, len(channels)):
        l = [Linear(channels[i - 1], channels[i])]
        if activation is not None:
            l.extend([activation])
        if batch_norm:
            l.extend([BatchNorm1d(channels[i])])

        layers.append(Sequential(*l))

    return Sequential(*layers)


class ECLIPSE(torch.nn.Module):

    def __init__(self, input_size, aggr='max', embedding_size=32, hidden_dims_ec=None,
                 hidden_dims_dec=None, batch_norm=True, activation=None, **kwargs):

        super(ECLIPSE, self).__init__()

        if hidden_dims_ec is None:
            hidden_dims_ec = [64, 64, 64]  # defaults for Verifyber encoder
        if hidden_dims_dec is None:
            hidden_dims_dec = [128]

        self.hidden_dims_ec = hidden_dims_ec
        self.hidden_dims_dec = hidden_dims_dec
        self.embedding_size = embedding_size
        self.batch_norm = batch_norm
        self.activation = activation

        self.enc_hidden_dims_ec = [2* input_size] + self.hidden_dims_ec
        self.enc_hidden_dims_dec = [self.enc_hidden_dims_ec[-1] * 2] + self.hidden_dims_dec

        self.dec_hidden_dims_dec = ([(self.enc_hidden_dims_ec[-1] + self.enc_hidden_dims_dec[-1]) * 2]
                                    + self.hidden_dims_dec[::-1] + [self.enc_hidden_dims_ec[-1]])
        self.dec_hidden_dims_ec = [2 * self.dec_hidden_dims_dec[-1]] + self.hidden_dims_ec[:-1:-1] + [input_size]

        self.conv1 = EdgeConv(MLP(self.enc_hidden_dims_ec, batch_norm=self.batch_norm, activation=self.activation), aggr)
        self.conv2 = EdgeConv(MLP(self.enc_hidden_dims_dec, batch_norm=self.batch_norm, activation=self.activation), aggr)

        self.lin1 = MLP([self.hidden_dims_ec[-1] + self.hidden_dims_dec[-1], self.embedding_size], activation=self.activation)
        self.lin2 = MLP([self.embedding_size, self.hidden_dims_ec[-1] + self.hidden_dims_dec[-1]], activation=self.activation)

        self.conv3 = EdgeConv(MLP(self.dec_hidden_dims_dec, batch_norm=self.batch_norm, activation=self.activation), aggr)
        self.conv4 = EdgeConv(MLP(self.dec_hidden_dims_ec, batch_norm=self.batch_norm, activation=self.activation), aggr)


    def forward(self, data):
        pos, batch, eidx = data.pos, data.batch, data.edge_index

        x1 = self.conv1(pos, eidx)
        x2 = self.conv2(x1, eidx)

        emb = self.lin1(torch.cat([x1, x2], dim=1))
        rev_emb = self.lin2(emb)

        rec_x = self.conv3(rev_emb, eidx)
        rec_x = self.conv4(rec_x, eidx)

        return rec_x


    def embed(self, data):
        pos, batch, eidx = data.pos, data.batch, data.edge_index

        x1 = self.conv1(pos, eidx)
        x2 = self.conv2(x1, eidx)

        x3 = self.lin1(torch.cat([x1, x2], dim=1))
        return global_mean_pool(x3, batch)


# ----------------------------------------------------------------------------- inference wrapper

def get_edge_index(n_points):
    idx = torch.arange(n_points - 1, dtype=torch.long)
    top = torch.cat([idx, idx + 1])
    bot = torch.cat([idx + 1, idx])

    return torch.stack([top, bot], dim=0).contiguous()


def get_geometric_data(streamlines):

    lines = [torch.as_tensor(line, dtype=torch.float32) for line in streamlines]

    data_list = []

    for line in lines:
        n_points = line.shape[0]
        eidx = get_edge_index(n_points)

        d = Data()
        d.x = line
        d.pos = line
        d.edge_index = eidx
        data_list.append(d)

    return data_list


class TorchECLIPSE:
    """Wraps the PyTorch model with the same interface as the WebGPU one:
    ``embed(streamlines)`` takes a list of (n_points, 3) arrays and returns an np.ndarray."""

    def __init__(self, model, device):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.embedding_size = model.embedding_size

    @property
    def on_gpu(self):
        return self.device.type != 'cpu'

    @torch.no_grad()  # grad mode is thread-local, so it must be set here and not only in the caller
    def embed(self, streamlines):
        batch = Batch.from_data_list(get_geometric_data(streamlines)).to(self.device)
        return self.model.embed(batch).cpu().numpy()


def load_torch_model(model_config, checkpoint_path, cuda=None):
    """Build the PyTorch model and load the checkpoint. cuda is the GPU index, or None for the CPU."""
    model_config = dict(model_config)
    activation_name = model_config.pop('activation', 'relu')
    model_config['activation'] = None if activation_name == '' else get_activation(activation_name)
    model = ECLIPSE(**model_config)

    state_dict = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(state_dict['model'], strict=True)

    return TorchECLIPSE(model, 'cpu' if cuda is None else f'cuda:{cuda}')
