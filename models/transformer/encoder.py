import torch
import torch.nn as nn

from models.transformer.self_attention import MultiHeadAttentionLayer
from models.transformer.positionwise_feedforward import PositionwiseFeedforwardLayer


class EncoderLayer(nn.Module):
    """
    One layer of Transformer Encoder
    """

    def __init__(self,
                 hid_dim,
                 n_heads,
                 pf_dim,
                 dropout,
                 device):
        super().__init__()

        # LayerNorm
        self.self_attn_layer_norm = nn.LayerNorm(hid_dim)
        self.ff_layer_norm = nn.LayerNorm(hid_dim)

        # Multi-head attention
        self.self_attention = MultiHeadAttentionLayer(
            hid_dim,
            n_heads,
            dropout,
            device
        )

        # Feedforward network
        self.positionwise_feedforward = PositionwiseFeedforwardLayer(
            hid_dim,
            pf_dim,
            dropout
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_mask):
        """
        src: [batch_size, src_len, hid_dim]
        src_mask: [batch_size, 1, 1, src_len]
        """

        # Self Attention
        _src, _ = self.self_attention(src, src, src, src_mask)

        # Residual connection + LayerNorm
        src = self.self_attn_layer_norm(src + self.dropout(_src))

        # Feed Forward
        _src = self.positionwise_feedforward(src)

        # Residual connection + LayerNorm
        src = self.ff_layer_norm(src + self.dropout(_src))

        return src


class Encoder(nn.Module):
    """
    Transformer Encoder
    """

    def __init__(self,
                 input_dim,
                 hid_dim,
                 n_layers,
                 n_heads,
                 pf_dim,
                 dropout,
                 device,
                 max_length = 512):
        super().__init__()

        self.device = device

        # Token embedding
        self.tok_embedding = nn.Embedding(input_dim, hid_dim)

        # Positional embedding
        self.pos_embedding = nn.Embedding(max_length, hid_dim)

        # Encoder layers
        self.layers = nn.ModuleList([
            EncoderLayer(
                hid_dim,
                n_heads,
                pf_dim,
                dropout,
                device
            )
            for _ in range(n_layers)
        ])

        self.dropout = nn.Dropout(dropout)

        # Scaling factor
        self.scale = torch.sqrt(torch.FloatTensor([hid_dim])).to(device)

    def forward(self, src, src_mask):
        """
        src: [batch_size, src_len]
        src_mask: [batch_size, 1, 1, src_len]
        """

        batch_size = src.shape[0]
        src_len = src.shape[1]

        # Create positional indices
        pos = torch.arange(0, src_len).unsqueeze(0).repeat(batch_size, 1).to(self.device)
        pos = pos.clamp(max=self.pos_embedding.num_embeddings - 1)
            # Embedding + positional encoding
        src = self.dropout(
            (self.tok_embedding(src) * self.scale) +
            self.pos_embedding(pos)
        )

        # Pass through encoder layers
        for layer in self.layers:
            src = layer(src, src_mask)

        # Output: [batch_size, src_len, hid_dim]
        return src