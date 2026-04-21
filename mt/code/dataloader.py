"""
This script provides functions that load in the Multi-30k data and return batches as needed for training.
For use and generation, see use of code in train.py function.


This code was generated with much assistance from Copilot in VisualStudio.
"""

import os
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN]

PAD_IDX = 0
UNK_IDX = 1
SOS_IDX = 2
EOS_IDX = 3


class Vocabulary:
    """Word-level vocabulary with special tokens."""

    def __init__(self, min_freq: int = 2, max_size: int = None):
        self.min_freq = min_freq
        self.max_size = max_size
        self.word2idx: dict = {}
        self.idx2word: dict = {}
        for i, tok in enumerate(SPECIAL_TOKENS):
            self.word2idx[tok] = i
            self.idx2word[i] = tok

    def build(self, tokenized_sentences):
        """Build vocab from a list of token lists."""
        counter = Counter(tok for sent in tokenized_sentences for tok in sent)
        candidates = counter.most_common(self.max_size)
        for word, freq in candidates:
            if freq < self.min_freq:
                break
            if word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def encode(self, tokens):
        return [self.word2idx.get(t, UNK_IDX) for t in tokens]

    def decode(self, indices):
        return [self.idx2word.get(i, UNK_TOKEN) for i in indices]

    def __len__(self):
        return len(self.word2idx)


def tokenize(text: str):
    """Basic whitespace tokenizer (lowercased)."""
    return text.lower().strip().split()


def read_txt(filepath: str):
    """Read a plain text file, returning one sentence per line."""
    with open(filepath, "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip()]


class Multi30kDataset(Dataset):
    """PyTorch Dataset for a single Multi30k split."""

    def __init__(self, src_sentences, tgt_sentences, src_vocab: Vocabulary,
                 tgt_vocab: Vocabulary):
        self.pairs = []
        for src_raw, tgt_raw in zip(src_sentences, tgt_sentences):
            src_tokens = tokenize(src_raw)
            tgt_tokens = tokenize(tgt_raw)
            src_ids = [SOS_IDX] + src_vocab.encode(src_tokens) + [EOS_IDX]
            tgt_ids = [SOS_IDX] + tgt_vocab.encode(tgt_tokens) + [EOS_IDX]
            self.pairs.append((src_ids, tgt_ids))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def collate_fn(batch):
    """Pad sequences within a batch to equal length and return tensors."""
    src_batch, tgt_batch = zip(*batch)

    max_src = max(len(s) for s in src_batch)
    max_tgt = max(len(t) for t in tgt_batch)

    src_padded = torch.full((len(batch), max_src), PAD_IDX, dtype=torch.long)
    tgt_padded = torch.full((len(batch), max_tgt), PAD_IDX, dtype=torch.long)
    src_lens = torch.zeros(len(batch), dtype=torch.long)
    tgt_lens = torch.zeros(len(batch), dtype=torch.long)

    for i, (src, tgt) in enumerate(zip(src_batch, tgt_batch)):
        src_padded[i, : len(src)] = torch.tensor(src, dtype=torch.long)
        tgt_padded[i, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)
        src_lens[i] = len(src)
        tgt_lens[i] = len(tgt)

    return src_padded, tgt_padded, src_lens, tgt_lens


def get_dataloaders(
    data_dir: str,
    src_lang: str = "en",
    tgt_lang: str = "de",
    split: str = "train",
    batch_size: int = 128,
    min_freq: int = 2,
    max_vocab_size: int = None,
    num_workers: int = 0,
):
    """
    Load a Multi30k split from .txt files and return DataLoader + vocabularies.

    Returns
    -------
    train_loader, src_vocab, tgt_vocab
    """

    src_file = os.path.join(data_dir, f"{split}.{src_lang}.txt")
    tgt_file = os.path.join(data_dir, f"{split}.{tgt_lang}.txt")
    if not os.path.exists(src_file):
        raise FileNotFoundError(f"Source file not found: {src_file}")
    if not os.path.exists(tgt_file):
        raise FileNotFoundError(f"Target file not found: {tgt_file}")

    train_src = read_txt(src_file)
    train_tgt = read_txt(tgt_file)
    if len(train_src) != len(train_tgt):
        raise ValueError(
            f"Line count mismatch for split '{split}': {src_file} has {len(train_src)} lines, "
            f"{tgt_file} has {len(train_tgt)} lines"
        )

    # Vocabulary built only from training data
    src_vocab = Vocabulary(min_freq=min_freq, max_size=max_vocab_size)
    tgt_vocab = Vocabulary(min_freq=min_freq, max_size=max_vocab_size)
    src_vocab.build([tokenize(s) for s in train_src])
    tgt_vocab.build([tokenize(t) for t in train_tgt])

    train_ds = Multi30kDataset(train_src, train_tgt, src_vocab, tgt_vocab)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=num_workers, pin_memory=True,
    )

    return train_loader, src_vocab, tgt_vocab
