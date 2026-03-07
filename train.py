import argparse
import torch
import pandas as pd

from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, random_split

import utils.data_utils as data_utils
import utils.model_utils as model_utils
import utils.other_utils as other_utils

from utils.dataset import TranslationDataset
from utils.collate import collate_fn

from models.transformer.encoder import Encoder
from models.transformer.decoder import Decoder
from models.transformer.seq2seq import Seq2Seq
from models.tokenizer import EnTokenizer, ViTokenizer


def main(config_fpath="config.yml"):

    print("Loading config...")
    config = data_utils.get_config(config_fpath)

    checkpoint = config["checkpoint"]

    d_model = config["d_model"]
    n_layers = config["n_layers"]
    n_heads = config["n_heads"]
    ffn_hidden = config["ffn_hidden"]
    drop_prob = config["drop_prob"]
    max_len = config["max_len"]

    init_lr = config["init_lr"]
    total_epoch = config["total_epoch"]
    clip = config["clip"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # =========================
    # LOAD TOKENIZER
    # =========================

    print("Loading tokenizers...")

    src_vocab = checkpoint['vocab']['src']
    tgt_vocab = checkpoint['vocab']['tgt']

    src_tok = EnTokenizer(src_vocab)
    tgt_tok = ViTokenizer(tgt_vocab)

    # =========================
    # LOAD DATASET
    # =========================

    print("Loading dataset...")

    src_sents = data_utils.read_sents(
    config["path"]["train"]["src"],
    max_len=1000
)

    tgt_sents = data_utils.read_sents(
        config["path"]["train"]["tgt"],
        max_len=1000
    )

    dataset = TranslationDataset(
        src_sents,
        tgt_sents,
        src_tok,
        tgt_tok
    )

    train_size = int(0.9 * len(dataset))
    valid_size = len(dataset) - train_size

    train_dataset, valid_dataset = random_split(
        dataset,
        [train_size, valid_size]
    )
    batch_size = config["batch_size"]
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=collate_fn
    )

    # =========================
    # BUILD MODEL
    # =========================

    print("Building model...")

    encoder = Encoder(
        input_dim=len(src_tok.vocab),
        hid_dim=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        pf_dim=ffn_hidden,
        dropout=drop_prob,
        device=device,
        max_length=max_len
    )

    decoder = Decoder(
        output_dim=len(tgt_tok.vocab),
        hid_dim=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        pf_dim=ffn_hidden,
        dropout=drop_prob,
        device=device,
        max_length=max_len
    )

    src_pad_id = src_tok.vocab.pad_id
    tgt_pad_id = tgt_tok.vocab.pad_id

    model = Seq2Seq(
        encoder,
        decoder,
        src_pad_id,
        tgt_pad_id,
        device
    ).to(device)

    print(f"Model parameters: {model_utils.count_parameters(model):,}")

    optimizer = Adam(model.parameters(), lr=init_lr)

    criterion = nn.CrossEntropyLoss(ignore_index=tgt_pad_id)

    best_loss = float("inf")

    results_path = f"{checkpoint['dir']}/{checkpoint['results']}"

    columns = ["epoch", "train_loss", "valid_loss", "BLEU"]
    results_df = pd.DataFrame(columns=columns)

    print("\nStart training...\n")

    # =========================
    # TRAIN LOOP
    # =========================

    for epoch in range(1, total_epoch + 1):

        with other_utils.TimeContextManager() as timer:

            train_loss = model_utils.train(
                epoch,
                model,
                train_loader,
                optimizer,
                criterion,
                clip
            )

            valid_loss = model_utils.evaluate(
                model,
                valid_loader,
                criterion
            )

            bleu = model_utils.calculate_dataloader_bleu(
                valid_loader,
                src_tok,
                tgt_tok,
                model,
                device,
                max_len=max_len,
                teacher_forcing=True
            ) * 100

        mins, secs = timer.get_time()

        print(f"Epoch {epoch}")
        print(f"Time: {mins}m {secs}s")
        print(f"Train Loss: {train_loss:.3f}")
        print(f"Valid Loss: {valid_loss:.3f}")
        print(f"BLEU: {bleu:.2f}")
        print("-" * 50)

        results_df.loc[len(results_df)] = [
            epoch,
            train_loss,
            valid_loss,
            bleu
        ]

        results_df.to_csv(results_path, index=False)

    print("Training finished!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="config.yml",
        help="config file path",
        dest="config_fpath",
    )

    args = parser.parse_args()

    main(**vars(args))