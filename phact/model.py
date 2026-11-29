"""The network (as in SolNet): stacked LSTM + a linear layer for the 24 hours."""
from torch import nn

LAYER1_PARAMS = ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0")


class LSTM(nn.Module):
    def __init__(self, n_inputs: int, hidden: int = 400, layers: int = 3, outputs: int = 24, dropout: float = 0.5):
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, hidden, layers, dropout=dropout, batch_first=True)
        self.linear = nn.Linear(hidden, outputs)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.linear(h[:, -1, :])


def freeze_layer1(model: LSTM):
    """Fine-tuning: the weights and biases of the first LSTM layer stay fixed."""
    for name, p in model.lstm.named_parameters():
        if name in LAYER1_PARAMS:
            p.requires_grad = False
