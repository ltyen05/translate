import torch
import torch.nn as nn

from models.transformer.self_attention import MultiHeadAttentionLayer
from models.transformer.positionwise_feedforward import PositionwiseFeedforwardLayer


class DecoderLayer(nn.Module):
    """
    Một layer của Transformer Decoder gồm:
    1. Masked Self Attention
    2. Encoder-Decoder Attention
    3. Positionwise Feedforward
    """

    def __init__(self,
                 hid_dim,
                 n_heads,
                 pf_dim,
                 dropout,
                 device):
        super().__init__()

        self.self_attn_layer_norm = nn.LayerNorm(hid_dim)
        self.enc_attn_layer_norm = nn.LayerNorm(hid_dim)
        self.ff_layer_norm = nn.LayerNorm(hid_dim)

        self.self_attention = MultiHeadAttentionLayer(
            hid_dim, n_heads, dropout, device)

        self.encoder_attention = MultiHeadAttentionLayer(
            hid_dim, n_heads, dropout, device)

        self.positionwise_feedforward = PositionwiseFeedforwardLayer(
            hid_dim,
            pf_dim,
            dropout
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, enc_src, tgt_mask, src_mask):

        # tgt = [batch size, tgt len, hid dim]
        # enc_src = [batch size, src len, hid dim]

        # 1. Masked Self Attention
        _tgt, _ = self.self_attention(tgt, tgt, tgt, tgt_mask)

        tgt = self.self_attn_layer_norm(
            tgt + self.dropout(_tgt)
        )

        # 2. Encoder Attention
        _tgt, attention = self.encoder_attention(
            tgt,
            enc_src,
            enc_src,
            src_mask
        )

        tgt = self.enc_attn_layer_norm(
            tgt + self.dropout(_tgt)
        )

        # 3. Feed Forward
        _tgt = self.positionwise_feedforward(tgt)

        tgt = self.ff_layer_norm(
            tgt + self.dropout(_tgt)
        )

        # tgt = [batch size, tgt len, hid dim]

        return tgt, attention


class Decoder(nn.Module):

    def __init__(self,
                 output_dim,
                 hid_dim,
                 n_layers,
                 n_heads,
                 pf_dim,
                 dropout,
                 device,
                 max_length= 512):

        super().__init__()

        self.device = device

        # Token embedding
        self.tok_embedding = nn.Embedding(output_dim, hid_dim)

        # Positional embedding
        self.pos_embedding = nn.Embedding(max_length, hid_dim)

        # Decoder layers
        self.layers = nn.ModuleList([
            DecoderLayer(
                hid_dim,
                n_heads,
                pf_dim,
                dropout,
                device
            )
            for _ in range(n_layers)
        ])

        # Output projection
        self.fc_out = nn.Linear(hid_dim, output_dim)

        self.dropout = nn.Dropout(dropout)

        # scaling factor
        self.scale = torch.sqrt(torch.FloatTensor([hid_dim])).to(device)

    def forward(self, tgt, enc_src, tgt_mask, src_mask):

        # tgt = [batch size, tgt len]
        # enc_src = [batch size, src len, hid dim]

        batch_size = tgt.shape[0]
        tgt_len = tgt.shape[1]

        pos = torch.arange(0, tgt_len).unsqueeze(0).repeat(batch_size, 1).to(self.device)

        pos = pos.clamp(max=self.pos_embedding.num_embeddings - 1)


        tgt = self.dropout(
            (self.tok_embedding(tgt) * self.scale) +
            self.pos_embedding(pos)
        )

        # tgt = [batch size, tgt len, hid dim]

        for layer in self.layers:
            tgt, attention = layer(
                tgt,
                enc_src,
                tgt_mask,
                src_mask
            )

        # tgt = [batch size, tgt len, hid dim]

        output = self.fc_out(tgt)

        # output = [batch size, tgt len, output dim]

        return output, attention