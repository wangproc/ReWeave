from __future__ import annotations


class AppearanceProjectionNetwork:
    @staticmethod
    def build(input_dim: int, embedding_dim: int, identities: int | None = None):
        import torch
        from torch import nn
        from torch.nn import functional

        class Network(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.projector = nn.Sequential(
                    nn.Linear(input_dim, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Dropout(0.10),
                    nn.Linear(256, embedding_dim),
                )
                self.classifier = (
                    nn.Linear(embedding_dim, identities, bias=False)
                    if identities is not None
                    else None
                )

            def embed(self, features):
                return functional.normalize(self.projector(features), dim=-1)

            def forward(self, features):
                embedding = self.embed(features)
                if self.classifier is None:
                    return embedding
                return self.classifier(embedding), embedding

        return Network()
