# The Bi-LSTM classifier used by both models. Only the calamanCy model also receives the tag features.
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

FUSIONS = ("concat", "separate_norm", "projection")


# embedding -> normalization -> Bi-LSTM -> dropout -> linear layer with 3 outputs
class BiLSTMClassifier(nn.Module):

    # builds the layers; the fusion option decides how tags and embeddings are combined
    def __init__(
        self,
        embedding_matrix,
        hidden_size: int = 128,
        num_classes: int = 3,
        dropout: float = 0.3,
        freeze_embeddings: bool = True,
        extra_feature_dim: int = 0,
        use_layernorm: bool = True,
        fusion: str = "concat",
        tag_proj_dim: int = 32,
        input_dropout: float = 0.0,
    ):
        super().__init__()
        if fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {FUSIONS}, got {fusion!r}")
        if fusion != "concat" and not use_layernorm:
            raise ValueError("use_layernorm=False is only defined for fusion='concat'")

        # word vectors from fastText, kept frozen so training does not change them
        weight = torch.as_tensor(embedding_matrix, dtype=torch.float32)
        embed_dim = weight.shape[1]
        self.embedding = nn.Embedding.from_pretrained(
            weight, freeze=freeze_embeddings, padding_idx=0
        )
        self.extra_feature_dim = extra_feature_dim
        self.input_dropout = input_dropout
        # no tags -> every fusion strategy reduces to the same model
        self.fusion = fusion if extra_feature_dim > 0 else "concat"

        # size of the Bi-LSTM input: word vector + tag features (or the 32-number projection of the tags)
        if self.fusion == "projection":
            lstm_input = embed_dim + tag_proj_dim
        else:
            lstm_input = embed_dim + extra_feature_dim

        # concat: one LayerNorm over everything; otherwise the words and the tags are normalized separately
        if self.fusion == "concat":
            # Identity() when LayerNorm is off (ablation)
            self.input_norm = nn.LayerNorm(lstm_input) if use_layernorm else nn.Identity()
        else:
            self.sem_norm = nn.LayerNorm(embed_dim)
            tag_width = tag_proj_dim if self.fusion == "projection" else extra_feature_dim
            self.tag_norm = nn.LayerNorm(tag_width)

        # the Bi-LSTM reads the review forwards and backwards
        self.lstm = nn.LSTM(
            input_size=lstm_input,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        # dropout, then a final layer that gives one score per class
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

        # created last, so earlier seeds still reproduce
        if self.fusion == "projection":
            self.tag_proj = nn.Linear(extra_feature_dim, tag_proj_dim)

    # returns the 3 class scores (no softmax here, the loss applies it)
    def forward(self, token_ids, lengths, extra_features=None):
        # look up the fastText vector of every word
        embedded = self.embedding(token_ids)

        if self.extra_feature_dim > 0 and extra_features is None:
            raise ValueError(
                f"Model expects extra_features of width {self.extra_feature_dim}, got None."
            )

        # combine the word vectors with the tag features (the baseline has no tags)
        if self.fusion == "concat":
            if self.extra_feature_dim > 0:
                embedded = torch.cat([embedded, extra_features], dim=-1)
            fused = self.input_norm(embedded)
        elif self.fusion == "separate_norm":
            fused = torch.cat([self.sem_norm(embedded), self.tag_norm(extra_features)], dim=-1)
        else:  # projection
            tags = self.tag_norm(self.tag_proj(extra_features))
            fused = torch.cat([self.sem_norm(embedded), tags], dim=-1)

        if self.training and self.input_dropout > 0:
            # one mask per review, shared across its tokens
            keep = 1.0 - self.input_dropout
            mask = fused.new_empty(fused.size(0), 1, fused.size(2)).bernoulli_(keep) / keep
            fused = fused * mask

        # pack the batch so the Bi-LSTM ignores the padding
        packed = pack_padded_sequence(
            fused, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        # run the Bi-LSTM and keep its last hidden state in each direction
        _, (h_n, _) = self.lstm(packed)
        # h_n: (num_directions=2, batch, hidden_size)
        # join the forward and backward states into one vector per review
        final_hidden = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        return self.fc(self.dropout(final_hidden))
