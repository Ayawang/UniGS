import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.sh_utils import eval_sh
from utils.general_utils import build_rotation
from typing import Literal

# 位置编码类，用于视图方向的频率编码
class PositionalEncoding(torch.nn.Module):
    def __init__(self, input_channels: int, n_frequencies: int, log_sampling: bool = True):
        """
        Defines a function that embeds x to (x, sin(2^k x), cos(2^k x), ...)
        in_channels: number of input channels (3 for both xyz and direction)
        """
        super().__init__()
        self.n_frequencies = n_frequencies
        self.input_channels = input_channels
        self.funcs = [torch.sin, torch.cos]
        self.output_channels = input_channels * (len(self.funcs) * n_frequencies + 1)

        max_frequencies = n_frequencies - 1
        if log_sampling:
            self.freq_bands = 2. ** torch.linspace(0., max_frequencies, steps=n_frequencies)

        else:
            self.freq_bands = torch.linspace(2. ** 0., 2. ** max_frequencies, steps=n_frequencies)

    def forward(self, x):
        """
        Embeds x to (x, sin(2^k x), cos(2^k x), ...)
        Different from the paper, "x" is also in the output
        See https://github.com/bmild/nerf/issues/12

        Inputs:
            x: (B, self.in_channels)

        Outputs:
            out: (B, self.out_channels)
        """
        out = [x]
        for freq in self.freq_bands:
            for func in self.funcs:
                out += [func(freq * x)]

        return torch.cat(out, -1)

    def get_output_n_channels(self) -> int:
        return self.output_channels


# 网络工厂类，用于构建 MLP 网络
class NetworkWithSkipLayers(torch.nn.Module):
    def __init__(self, skip_layers, output_layers) -> None:
        super().__init__()

        self.skip_layers = skip_layers
        self.output_layers = output_layers

    def forward(self, x):
        input = x
        for i in self.skip_layers:
            y = i(input)
            input = torch.concat([x, y], dim=-1)
        return self.output_layers(input)


class NetworkFactory:
    seed: int = 1337

    def __init__(self, tcnn: bool = True):
        self.tcnn = tcnn

    def _get_seed(self):
        try:
            return NetworkFactory.seed
        finally:
            NetworkFactory.seed += 1

    def get_linear(self, in_features: int, out_features: int):
        return self.get_network(
            n_input_dims=in_features,
            n_output_dims=out_features,
            n_layers=1,
            n_neurons=out_features,
            activation="ReLU",
            output_activation="None",
        )

    def get_network(
            self,
            n_input_dims: int,
            n_output_dims: int,
            n_layers: int,
            n_neurons: int,
            activation: Literal["ReLU", "None"],
            output_activation: Literal["ReLU", "Sigmoid", "None"],
    ):
        assert n_layers > 0 and n_neurons > 0

        if self.tcnn is True:
            import tinycudann as tcnn
            otype = "FullyFusedMLP"
            if n_neurons > 128:
                otype = "CutlassMLP"
            return tcnn.Network(
                n_input_dims=n_input_dims,
                n_output_dims=n_output_dims,
                network_config={
                    "otype": otype,
                    "activation": activation,
                    "output_activation": output_activation,
                    "n_neurons": n_neurons,
                    "n_hidden_layers": n_layers - 1,
                },
                seed=self._get_seed(),
            )

        # PyTorch
        model_list = []
        # hidden layers
        in_features = n_input_dims
        for i in range(n_layers - 1):
            model_list += self._get_torch_layer(in_features, n_neurons, activation)
            in_features = n_neurons  # next layer's in_features
        # output layer
        model_list += self._get_torch_layer(in_features, n_output_dims, output_activation)

        return nn.Sequential(*model_list)

    def get_network_with_skip_layers(
            self,
            n_input_dims: int,
            n_output_dims: int,
            n_layers: int,
            n_neurons: int,
            activation: Literal["ReLU", "None"],
            output_activation: Literal["ReLU", "Sigmoid", "None"],
            skips: list[int] = [],
    ):
        original_n_input_dims = n_input_dims

        # build skip layers
        skip_layer_list = []
        initialized_layers = 0
        n_input_dims = original_n_input_dims
        for i in skips:
            n_layers_to_create = i - initialized_layers
            skip_layer_list.append(self.get_network(
                n_input_dims=n_input_dims,
                n_output_dims=n_neurons,
                n_layers=n_layers_to_create,
                n_neurons=n_neurons,
                activation=activation,
                output_activation=activation,
            ))
            n_input_dims = n_neurons + original_n_input_dims
            initialized_layers += n_layers_to_create
        skip_layers = nn.ModuleList(skip_layer_list)

        # build left layers
        output = self.get_network(
            n_input_dims=n_input_dims,
            n_output_dims=n_output_dims,
            n_layers=n_layers - initialized_layers,
            n_neurons=n_neurons,
            activation=activation,
            output_activation=output_activation,
        )

        return NetworkWithSkipLayers(skip_layers, output)

    def _get_torch_activation(self, name: str):
        if name == "None":
            return None
        if name == "ReLU":
            return nn.ReLU()
        if name == "Sigmoid":
            return nn.Sigmoid()
        raise ValueError("unsupported activation type {}".format(name))

    def _get_torch_layer(self, in_features: int, out_features: int, activation_name: str) -> list:
        model_list = []
        layer = nn.Linear(in_features, out_features)
        activation = self._get_torch_activation(activation_name)
        model_list.append(layer)
        if activation is not None:
            model_list.append(activation)

        return model_list


# 外观嵌入模型，处理高斯特征、嵌入和视图方向
class AppearanceEmbeddingModel(nn.Module):
    def __init__(self, n_gaussian_feature_dims=64, n_appearance_embedding_dims=32, n_appearances=1,
                 is_view_dependent=True):
        super().__init__()
        self.embedding = nn.Embedding(n_appearances, n_appearance_embedding_dims)
        n_input_dims = n_gaussian_feature_dims + n_appearance_embedding_dims
        if is_view_dependent:
            self.view_encoding = PositionalEncoding(3, 4)
            n_input_dims += self.view_encoding.get_output_n_channels()
        else:
            self.view_encoding = None
        network_factory = NetworkFactory(tcnn=False)
        self.network = network_factory.get_network_with_skip_layers(
            n_input_dims=n_input_dims,
            n_output_dims=3,
            n_layers=3,
            n_neurons=64,
            activation="ReLU",
            output_activation="Sigmoid",
            skips=[]
        )

    def forward(self, gaussian_features, appearance_id, view_dirs=None):
        appearance_embeddings = self.embedding(appearance_id)  # [1, n_appearance_embedding_dims]
        # 扩展到匹配 gaussian_features 的点数
        appearance_embeddings = appearance_embeddings.repeat(gaussian_features.shape[0],
                                                             1)  # [M, n_appearance_embedding_dims]
        inputs = [gaussian_features, appearance_embeddings]
        if self.view_encoding is not None and view_dirs is not None:
            view_encodings = self.view_encoding(view_dirs)
            inputs.append(view_encodings)
        return self.network(torch.cat(inputs, dim=-1))