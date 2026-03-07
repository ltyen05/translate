from abc import ABC, abstractmethod

import spacy
from pyvi import ViTokenizer as PyViTokenizer

from models.vocabulary import Vocabulary


class BaseTokenizer(ABC):

    def __init__(self, vocab_fpath=None):
        self.vocab = Vocabulary()

        if vocab_fpath:
            self.load_vocab(vocab_fpath)

    @abstractmethod
    def tokenize(self, sentence):
        pass

    @abstractmethod
    def detokenize(self, tokens):
        pass

    # build vocabulary
    def build_vocab(self, sentences, min_freq=1, vocab_size=None):

        tokenized_sents = []

        for sent in sentences:
            tokens = self.tokenize(sent)
            tokenized_sents.append(tokens)

        self.vocab.add_words(tokenized_sents, min_freq, vocab_size)

    # save vocab
    def save_vocab(self, vocab_fpath):

        with open(vocab_fpath, "w", encoding="utf-8") as f:
            for token in self.vocab.word2id.keys():
                f.write(token + "\n")

    # load vocab
    def load_vocab(self, vocab_fpath):

        with open(vocab_fpath, "r", encoding="utf-8") as f:
            for token in f:
                self.vocab.add(token.rstrip("\n"))
    def encode(self, sentence):

        tokens = self.tokenize(sentence)

        ids = []

        for token in tokens:
            if token in self.vocab.word2id:
                ids.append(self.vocab.word2id[token])
            else:
                ids.append(self.vocab.word2id.get("<unk>", 0))

        return ids


    # convert ids -> sentence
    def decode(self, ids):

        tokens = []

        for i in ids:
            if i in self.vocab.id2word:
                tokens.append(self.vocab.id2word[i])

        return self.detokenize(tokens)

# Vietnamese tokenizer
class ViTokenizer(BaseTokenizer):

    def tokenize(self, sentence):

        if len(sentence.strip()) == 0:
            return []

        return PyViTokenizer.tokenize(sentence).split()

    def detokenize(self, tokens):

        return " ".join(tokens)


# English tokenizer
class EnTokenizer(BaseTokenizer):

    def __init__(self, vocab_fpath=None):

        super().__init__(vocab_fpath)

        self.spacy_en = spacy.load(
            "en_core_web_sm",
            disable=["parser", "tagger", "ner"]
        )

    def tokenize(self, sentence):

        return [tok.text for tok in self.spacy_en.tokenizer(sentence)]

    def detokenize(self, tokens):

        return " ".join(tokens)