
import torch
import torch.nn as nn
import torch.nn.functional as F

class TextGuidedImageProjector(nn.Module):

    def __init__(
        self,
        embedding_dim: int = 1024,
        hidden_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        image_features = F.normalize(image_features.float(), dim=-1)
        corrected = image_features + self.mlp(image_features)
        return F.normalize(corrected, dim=-1)
