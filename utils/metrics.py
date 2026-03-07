import torch
from tqdm import tqdm
import sacrebleu

from models.tokenizer import EnTokenizer, ViTokenizer
from models.transformer.encoder import Encoder
from models.transformer.decoder import Decoder
from models.transformer.seq2seq import Seq2Seq


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# load tokenizer
en_tokenizer = EnTokenizer("dataset/IWSLT15_en-vi/vocab.en.txt")
vi_tokenizer = ViTokenizer("dataset/IWSLT15_en-vi/vocab.vi.txt")


# load model
encoder = Encoder(
    input_dim=len(en_tokenizer.vocab),
    hid_dim=256,
    n_layers=3,
    n_heads=8,
    pf_dim=512,
    dropout=0.1,
)

decoder = Decoder(
    output_dim=len(vi_tokenizer.vocab),
    hid_dim=256,
    n_layers=3,
    n_heads=8,
    pf_dim=512,
    dropout=0.1,
)

model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)

model.load_state_dict(torch.load("model.pt", map_location=DEVICE))
model.eval()


# translate function
def translate(sentence):

    tokens = en_tokenizer.encode(sentence)
    src_tensor = torch.LongTensor(tokens).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model.translate(src_tensor)

    trg_tokens = output.squeeze().tolist()
    translation = vi_tokenizer.decode(trg_tokens)

    return translation


# load test data
src_file = "dataset/IWSLT15_en-vi/tst2013.en.txt"
trg_file = "dataset/IWSLT15_en-vi/tst2013.vi.txt"

src_sentences = open(src_file, encoding="utf8").read().splitlines()
trg_sentences = open(trg_file, encoding="utf8").read().splitlines()


predictions = []
references = []

for src, trg in tqdm(zip(src_sentences, trg_sentences), total=len(src_sentences)):
    
    pred = translate(src)

    predictions.append(pred)
    references.append([trg])


# BLEU score
bleu = sacrebleu.corpus_bleu(predictions, references)

print("BLEU score:", bleu.score)