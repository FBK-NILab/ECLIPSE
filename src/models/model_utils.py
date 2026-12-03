from .ECLIPSE import ECLIPSE, _ACTIVATIONS


_available_activations = [item for item in _ACTIVATIONS if item is not None]


def get_model(model_config: dict, state_dict: dict, device=None) -> ECLIPSE:
    """Build ECLIPSE from its configuration and weights.

    device is a wgpu.GPUDevice (see ``webgpu_device``), or None to run on the CPU.
    """
    model_config = dict(model_config)
    activation_name = model_config.pop('activation', 'relu')
    activation = None if activation_name == '' else activation_name.lower()
    assert activation is None or activation in _available_activations, (
        f'The activation chosen ({activation_name}) in the configuration file is not supported yet,'
        f' please choose one among {_available_activations}'
    )
    return ECLIPSE(state_dict, activation=activation, device=device, **model_config)
