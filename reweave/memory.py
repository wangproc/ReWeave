"""Memory-conditioned identity scoring over frame-event descriptors."""
import numpy as np
import torch
from torch import nn

def pair_features(history, candidate):
    h, z = np.asarray(history, np.float32), np.asarray(candidate, np.float32)
    if h.shape != z.shape or h.shape[-1] != 256:
        raise ValueError('Expected aligned 128-frame + 128-event descriptors')
    return np.concatenate([np.abs(h-z), h*z], axis=-1)

class IdentityMemory:
    def __init__(self, path):
        checkpoint = torch.load(path, map_location='cpu')
        self.net = RelationNet().eval()
        self.net.load_state_dict(checkpoint['state_dict'])

    def score(self, histories, candidates):
        with torch.inference_mode():
            x = torch.from_numpy(pair_features(histories, candidates))
            return torch.sigmoid(self.net(x)).numpy()


class RelationNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)
