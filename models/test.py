from models.tokenizer import EnTokenizer, ViTokenizer
en_tok = EnTokenizer()
vi_tok = ViTokenizer()

print(en_tok.tokenize("I love you"))
print(vi_tok.tokenize("Tôi yêu bạn"))