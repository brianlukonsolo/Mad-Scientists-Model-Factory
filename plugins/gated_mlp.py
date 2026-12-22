"""Example plugin: a small gated network."""

PLUGIN = {
    "name": "gated-mlp",
    "summary": "Two gated blocks: each unit learns how much of its signal to let through.",
    "options": {"width": 256, "dropout": 0.1},
}


def build(in_dim, out_dim, options):
    import torch
    from torch import nn

    width, dropout = int(options["width"]), float(options["dropout"])

    class Gated(nn.Module):
        def __init__(self, d_in):
            super().__init__()
            self.value, self.gate, self.norm = nn.Linear(d_in, width), nn.Linear(d_in, width), nn.LayerNorm(width)
            self.drop = nn.Dropout(dropout)

        def forward(self, x):
            return self.drop(self.norm(self.value(x) * torch.sigmoid(self.gate(x))))

    return nn.Sequential(Gated(in_dim), Gated(width), nn.Linear(width, out_dim))
