"""Load the external Llama 2 vocabulary without inserting special tokens."""

from tokenizers import Tokenizer


def load_tokenizer(path):
    tokenizer = Tokenizer.from_file(str(path))
    if tokenizer.get_vocab_size() != 32000 or tokenizer.token_to_id("</s>") != 2:
        raise ValueError("Expected a Llama 2 tokenizer with 32,000 entries and EOS ID 2")
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer
