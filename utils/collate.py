from torch.nn.utils.rnn import pad_sequence


def collate_fn(batch):

    src_batch = []
    tgt_batch = []

    for item in batch:
        src_batch.append(item["src"])
        tgt_batch.append(item["tgt"])

    src_batch = pad_sequence(src_batch, batch_first=True, padding_value=0)
    tgt_batch = pad_sequence(tgt_batch, batch_first=True, padding_value=0)

    return {
        "src": src_batch,
        "tgt": tgt_batch
    }