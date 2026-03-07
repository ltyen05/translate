import torch
from torch.utils.data import Dataset


class TranslationDataset(Dataset):

    def __init__(self, src_sents, tgt_sents, src_tok, tgt_tok):

        self.src_sents = src_sents
        self.tgt_sents = tgt_sents
        self.src_tok = src_tok
        self.tgt_tok = tgt_tok

    def __len__(self):
        return len(self.src_sents)

    def __getitem__(self, idx):

        src = self.src_sents[idx]
        tgt = self.tgt_sents[idx]

        src_ids = self.src_tok.encode(src)
        tgt_ids = self.tgt_tok.encode(tgt)

        src_ids = torch.tensor(src_ids, dtype=torch.long)
        tgt_ids = torch.tensor(tgt_ids, dtype=torch.long)

        return {
            "src": src_ids,
            "tgt": tgt_ids
        }