# Turns token ids (and the optional tag features) into PyTorch batches.
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


# holds the token ids, labels and optional tag features of one split (no features = baseline)
class ReviewDataset(Dataset):

    # checks that the features line up with the tokens
    def __init__(self, encoded_sequences, labels, features=None):
        assert len(encoded_sequences) == len(labels)
        if features is not None:
            assert len(features) == len(labels)
            for seq, feat in zip(encoded_sequences, features):
                assert len(seq) == len(feat), "features must align 1:1 with tokens"
        self.sequences = encoded_sequences
        self.labels = labels
        self.features = features

    # number of reviews
    def __len__(self) -> int:
        return len(self.sequences)

    # width of the tag features (0 for the baseline)
    @property
    def feature_dim(self) -> int:
        return 0 if self.features is None else int(self.features[0].shape[1])

    # returns one review as tensors
    def __getitem__(self, idx: int):
        seq = torch.tensor(self.sequences[idx], dtype=torch.long)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.features is None:
            return seq, None, label
        feat = torch.tensor(np.asarray(self.features[idx]), dtype=torch.float32)
        return seq, feat, label


# pads the reviews of a batch to the same length
def collate_fn(batch):
    sequences, features, labels = zip(*batch)
    # real length of each review, so the padding can be ignored later
    lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
    # pad with zeros up to the longest review of the batch
    padded_ids = pad_sequence(sequences, batch_first=True, padding_value=0)
    labels = torch.stack(labels)

    if features[0] is None:
        return padded_ids, lengths, None, labels

    padded_feats = pad_sequence(features, batch_first=True, padding_value=0.0)
    return padded_ids, lengths, padded_feats, labels
