import torch
from torch.utils.data import DataLoader, Dataset
import utils.data_utils as data_utils

from models.tokenizer import EnTokenizer, ViTokenizer


class TranslationDataset(Dataset):
    def __init__(self, src_sents, tgt_sents, src_tok, tgt_tok):
        self.src_sents = src_sents
        self.tgt_sents = tgt_sents
        self.src_tok = src_tok
        self.tgt_tok = tgt_tok

    def __len__(self):
        return len(self.src_sents)

    def __getitem__(self, idx):
        src = self.src_tok.encode(self.src_sents[idx])
        tgt = self.tgt_tok.encode(self.tgt_sents[idx])

        src = torch.tensor(src)
        tgt = torch.tensor(tgt)

        return src, tgt


def collate_fn(batch):

    src_batch = [item[0] for item in batch]
    tgt_batch = [item[1] for item in batch]

    src_pad = data_utils.pad_tensor(src_batch, pad_id=0)
    tgt_pad = data_utils.pad_tensor(tgt_batch, pad_id=0)

    return src_pad, tgt_pad


def main():

    print("Loading sentences...")

    src_sents = data_utils.read_sents("dataset/IWSLT15_en-vi/train.en.txt")
    tgt_sents = data_utils.read_sents("dataset/IWSLT15_en-vi/train.vi.txt")

    print("Loading vocab...")

    src_tok = EnTokenizer("dataset/IWSLT15_en-vi/vocab.en.txt")
    tgt_tok = ViTokenizer("dataset/IWSLT15_en-vi/vocab.vi.txt")

    print("Building dataset...")

    dataset = TranslationDataset(src_sents, tgt_sents, src_tok, tgt_tok)

    train_size = int(0.9 * len(dataset))
    valid_size = len(dataset) - train_size

    train_dataset, valid_dataset = torch.utils.data.random_split(
        dataset, [train_size, valid_size]
    )

    print("Creating dataloaders...")

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        collate_fn=collate_fn
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=32,
        collate_fn=collate_fn
    )

    print("Saving dataloaders...")

    torch.save(
        {
            "train_loader": train_loader,
            "valid_loader": valid_loader
        },
        "checkpoints/dataloaders.pt"
    )

    print("Done!")


if __name__ == "__main__":
    main()