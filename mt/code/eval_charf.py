"""
eval_charf.py - This code evaluates the Seq2Seq model using character n-gram F-score.

This script loads a trained model, generates predictions via greedy or beam search decoding,
and computes the character F-score.

This code was generated with much assistance from Copilot in VisualStudio.

Example Usage
-------
python eval_charf.py \
    --data_dir /project/ling22800/common/mt/data/en-de \
    --model_name checkpoints \
    --split val \
    --ngram 3 \
    --beta 3 \
    --beam_width 3
"""

import argparse
import os
import pickle
import unicodedata
from collections import defaultdict

import torch

from dataloader import read_txt, tokenize
from model import Seq2Seq
from decoding import greedy_decode, beam_decode, encode_source


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate model using character n-gram F-score.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing <split>.<lang>.txt files")
    parser.add_argument("--model_name", type=str, default="checkpoints", help="Name of folder containing model artifacts")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional explicit path to a trained model checkpoint")
    parser.add_argument("--src_vocab", type=str, default=None, help="Optional explicit path to the saved source vocabulary")
    parser.add_argument("--tgt_vocab", type=str, default=None, help="Optional explicit path to the saved target vocabulary")
    parser.add_argument("--split", type=str, default="val", help="Dataset split prefix to load, e.g. train, val, or test_2016_flickr")
    parser.add_argument("--src_lang", type=str, required=True, help="Source language code")
    parser.add_argument("--tgt_lang", type=str, required=True, help="Target language code")
    parser.add_argument("--max_decode_len", type=int, default=None, help="Maximum decoding length; if unset, uses a source-length-based default")
    parser.add_argument("--ngram", type=int, default=6, help="Character n-gram order for F-score calculation (default: 3)")
    parser.add_argument("--beta", type=float, default=3.0, help="Beta parameter for F-score weighting (default: 3.0)")
    parser.add_argument("--spaces", action="store_true", help="Include spaces in character n-gram extraction")
    parser.add_argument("--max_sentences", type=int, default=None, help="Maximum number of sentences to evaluate (default: all)")
    parser.add_argument("--beam_width", type=int, default=None, help="Beam width for beam search decoding. If None, uses greedy decoding.")
    return parser.parse_args()


def load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def read_sentences(path):
    if path.endswith(".txt"):
        return read_txt(path)
    raise ValueError(f"Unsupported file extension for input file: {path}")


def resolve_split_paths(data_dir, split, src_lang, tgt_lang):
    candidates = [
        (os.path.join(data_dir, f"{split}.{src_lang}.txt"), os.path.join(data_dir, f"{split}.{tgt_lang}.txt")),
    ]

    for src_path, tgt_path in candidates:
        if os.path.exists(src_path) and os.path.exists(tgt_path):
            return src_path, tgt_path

    attempted = ", ".join(
        f"{src_path} / {tgt_path}" for src_path, tgt_path in candidates
    )
    raise FileNotFoundError(
        f"Could not find matching source/target split files for '{split}'. Tried: {attempted}"
    )


def load_split_sentences(data_dir, split, src_lang, tgt_lang, src_file=None, tgt_file=None):
    """Load source and target sentences from dataset split or explicit files."""
    if (src_file is None) ^ (tgt_file is None):
        raise ValueError("--src_file and --tgt_file must be provided together.")

    if src_file and tgt_file:
        src_path = src_file
        tgt_path = tgt_file
    else:
        src_path, tgt_path = resolve_split_paths(data_dir, split, src_lang, tgt_lang)

    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Source split file not found: {src_path}")
    if not os.path.exists(tgt_path):
        raise FileNotFoundError(f"Target split file not found: {tgt_path}")

    src_sentences = read_sentences(src_path)
    tgt_sentences = read_sentences(tgt_path)
    if len(src_sentences) != len(tgt_sentences):
        raise ValueError(
            f"Line count mismatch: {src_path} has {len(src_sentences)} lines, "
            f"but {tgt_path} has {len(tgt_sentences)} lines."
        )

    return src_sentences, tgt_sentences


def extract_ngrams(text, ngram_order, spaces=False):
    """
    Extract character n-grams from text.
    
    Parameters
    ----------
    text : str
        Input text
    ngram_order : int
        Maximum n-gram order to extract (1 to ngram_order)
    spaces : bool
        Whether to include spaces in n-gram extraction
    
    Returns
    -------
    dict
        Dictionary mapping n-gram lengths to dictionaries of n-grams and their counts
    """
    if not spaces:
        text = ''.join(text.split())
    else:
        text = text.strip()

    ngrams = defaultdict(lambda: defaultdict(int))
    for length in range(ngram_order):
        for start_pos in range(len(text)):
            end_pos = start_pos + length + 1
            if end_pos <= len(text):
                ngrams[length][tuple(text[start_pos:end_pos])] += 1
    return ngrams


def build_allowed_punctuation(tgt_vocab):
    """Collect punctuation chars that can appear in model-generated target tokens."""
    allowed = set()
    for token in tgt_vocab.idx2word.values():
        if token.startswith("<") and token.endswith(">"):
            continue
        for ch in token:
            if unicodedata.category(ch).startswith("P"):
                allowed.add(ch)
    return allowed


def normalize_for_charf(text, allowed_punctuation):
    """Lowercase text and drop punctuation chars not available in target vocab."""
    text = text.lower()
    out = []
    for ch in text:
        if unicodedata.category(ch).startswith("P") and ch not in allowed_punctuation:
            continue
        out.append(ch)
    return "".join(out)


def compute_charf(references, hypotheses, ngram_order, beta=3.0, allowed_punctuation=None):
    """
    Compute character F-score for specific n-gram order.
    
    Parameters
    ----------
    references : list
        List of reference sentences
    hypotheses : list
        List of hypothesis (predicted) sentences
    ngram_order : int
        Which n-gram order to compute F-score for (0-indexed)
    beta : float
        Beta weighting for F-score
    
    Returns
    -------
    tuple
        (f_score, precision, recall)
    """
    correct = 0
    total_hyp = 0
    total_ref = 0
    allowed_punctuation = allowed_punctuation or set()

    for ref, hyp in zip(references, hypotheses):
        ref = normalize_for_charf(ref, allowed_punctuation)
        hyp = normalize_for_charf(hyp, allowed_punctuation)
        ngrams_ref = extract_ngrams(ref, ngram_order + 1)
        ngrams_hyp = extract_ngrams(hyp, ngram_order + 1)

        # Count matches at the specific n-gram order
        if ngram_order in ngrams_hyp:
            for chain in ngrams_hyp[ngram_order]:
                total_hyp += ngrams_hyp[ngram_order][chain]
                if chain in ngrams_ref[ngram_order]:
                    correct += min(ngrams_hyp[ngram_order][chain], ngrams_ref[ngram_order][chain])

        if ngram_order in ngrams_ref:
            for chain in ngrams_ref[ngram_order]:
                total_ref += ngrams_ref[ngram_order][chain]

    # Compute precision and recall
    precision = correct / total_hyp if total_hyp > 0 else 0.0
    recall = correct / total_ref if total_ref > 0 else 0.0

    # Compute F-score
    if precision + recall > 0:
        f_score = (1 + beta**2) * (precision * recall) / ((beta**2 * precision) + recall)
    else:
        f_score = 0.0

    return f_score, precision, recall


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = args.checkpoint or os.path.join(args.model_name, "final_model.pt")
    src_vocab_path = args.src_vocab or os.path.join(args.model_name, "src_vocab.pkl")
    tgt_vocab_path = args.tgt_vocab or os.path.join(args.model_name, "tgt_vocab.pkl")

    decoding_method = "Beam Search" if args.beam_width else "Greedy"
    print("=" * 70)
    print(f"Character n-gram F-Score Evaluation ({decoding_method} Decoding)")
    print("=" * 70)
    print(f"Setup: Device          : {device}")
    print(f"Setup: Model dir       : {os.path.abspath(args.model_name)}")
    print(f"Setup: Checkpoint      : {os.path.abspath(checkpoint_path)}")
    print(f"Setup: Source vocab    : {os.path.abspath(src_vocab_path)}")
    print(f"Setup: Target vocab    : {os.path.abspath(tgt_vocab_path)}")
    print(f"Setup: Split           : {args.split}")
    print(f"Setup: N-gram order    : {args.ngram}")
    print(f"Setup: Beta            : {args.beta}")
    print(f"Setup: Include spaces  : {args.spaces}")
    if args.beam_width:
        print(f"Setup: Beam width      : {args.beam_width}")

    # Load vocabularies
    print("\nLoad: Loading vocabularies ...")
    src_vocab = load_pickle(src_vocab_path)
    tgt_vocab = load_pickle(tgt_vocab_path)
    print(f"Load: Source vocab size: {len(src_vocab)}")
    print(f"Load: Target vocab size: {len(tgt_vocab)}")
    allowed_punctuation = build_allowed_punctuation(tgt_vocab)
    print(
        "Load: chrF normalization: case-insensitive, "
        f"allowed punctuation chars={len(allowed_punctuation)}"
    )

    # Load checkpoint and model
    print("Load: Loading checkpoint ...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    params = checkpoint.get("params", {})
    if not params:
        raise ValueError("Checkpoint does not contain training parameters under 'params'.")

    max_decode_len = args.max_decode_len
    model = Seq2Seq(
        src_vocab_size=params["src_vocab_size"],
        tgt_vocab_size=params["tgt_vocab_size"],
        embed_dim=params["embed_dim"],
        hidden_dim=params["hidden_dim"],
        num_layers=params["num_layers"],
        dropout=params["dropout"],
        device=device,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print("Load: Model restored successfully.")

    # Load dataset
    print("Data: Loading split sentences ...")
    src_sentences, tgt_sentences = load_split_sentences(
        args.data_dir,
        args.split,
        args.src_lang,
        args.tgt_lang,
        src_file=None,
        tgt_file=None,
    )
    total_sentences = len(src_sentences)
    print(f"Data: Loaded {total_sentences:,} sentence pairs.")

    # Limit number of sentences if requested
    if args.max_sentences is not None:
        total_sentences = min(args.max_sentences, total_sentences)
        src_sentences = src_sentences[:total_sentences]
        tgt_sentences = tgt_sentences[:total_sentences]
        print(f"Data: Evaluating on {total_sentences:,} sentences.")

    # Generate predictions
    print(f"\nDecode: Beginning {decoding_method.lower()} decoding ({total_sentences} sentences)...")
    predictions = []
    references = []

    for idx in range(total_sentences):
        if (idx + 1) % 100 == 0 or idx == total_sentences - 1:
            print(f"  Decode Progress: {idx + 1}/{total_sentences}")

        src_sentence = src_sentences[idx]
        tgt_sentence = tgt_sentences[idx]
        src_tensor = encode_source(src_sentence, src_vocab, None, device)
        decode_len = max_decode_len or min(200, max(50, len(tokenize(src_sentence)) * 2 + 10))
        
        if args.beam_width:
            prediction = beam_decode(model, src_tensor, tgt_vocab, decode_len, args.beam_width)
        else:
            prediction = greedy_decode(model, src_tensor, tgt_vocab, decode_len)

        predictions.append(prediction)
        references.append(tgt_sentence)

    # Compute character F-score for the specific n-gram order
    print(f"\nEval: Computing character F-score for {args.ngram}-grams...")
    f_score, precision, recall = compute_charf(
        references,
        predictions,
        args.ngram - 1,
        beta=args.beta,
        allowed_punctuation=allowed_punctuation,
    )

    print("=" * 70)
    print(f"Character {args.ngram}-gram F-Score Results:")
    print("=" * 70)
    print(f"F-Score  : {f_score:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
