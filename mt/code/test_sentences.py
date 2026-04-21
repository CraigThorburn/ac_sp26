"""
test_sentences.py - Will print some test sentences with the models prediction for the validation set.

Example
-------
python test_sentences.py \
    --data_dir /project/ling22800/common/mt/data/en-de \
    --model_name checkpoints \
    --split val \
    --num_sentences 10 \
    --beam_width 3
"""

import argparse
import os
import pickle

import torch

from dataloader import read_txt, tokenize
from model import Seq2Seq
from decoding import greedy_decode, beam_decode, encode_source


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run greedy decoding and print source/prediction/reference sentences.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing <split>.<lang>.txt files")
    parser.add_argument("--src_file", type=str, default=None, help="Optional explicit source .txt file path. Overrides --data_dir/--split.")
    parser.add_argument("--tgt_file", type=str, default=None, help="Optional explicit target .txt file path. Overrides --data_dir/--split.")
    parser.add_argument("--model_name", type=str, default="checkpoints", help="Name of folder containing model artifacts")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional explicit path to a trained model checkpoint")
    parser.add_argument("--src_vocab", type=str, default=None, help="Optional explicit path to the saved source vocabulary")
    parser.add_argument("--tgt_vocab", type=str, default=None, help="Optional explicit path to the saved target vocabulary")
    parser.add_argument("--split", type=str, default="val", help="Dataset split prefix to load, e.g. train, val, or test_2016_flickr")
    parser.add_argument("--src_lang", type=str, required=True, help="Source language code")
    parser.add_argument("--tgt_lang", type=str, required=True, help="Target language code")
    parser.add_argument("--num_sentences", type=int, default=10, help="Number of examples to print")
    parser.add_argument("--max_decode_len", type=int, default=None, help="Maximum decoding length; if unset, uses a source-length-based default")
    parser.add_argument("--start_index", type=int, default=0, help="Starting sentence index within the chosen split")
    parser.add_argument("--beam_width", type=int, default=None, help="Beam width for beam search decoding. If None, uses greedy decoding.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = args.checkpoint or os.path.join(args.model_name, "final_model.pt")
    src_vocab_path = args.src_vocab or os.path.join(args.model_name, "src_vocab.pkl")
    tgt_vocab_path = args.tgt_vocab or os.path.join(args.model_name, "tgt_vocab.pkl")

    decoding_method = "Beam Search" if args.beam_width else "Greedy"
    print("=" * 60)
    print(f"{decoding_method} Decoding Evaluation")
    print("=" * 60)
    print(f"Setup: Device         : {device}")
    print(f"Setup: Model dir      : {os.path.abspath(args.model_name)}")
    print(f"Setup: Checkpoint     : {os.path.abspath(checkpoint_path)}")
    print(f"Setup: Source vocab   : {os.path.abspath(src_vocab_path)}")
    print(f"Setup: Target vocab   : {os.path.abspath(tgt_vocab_path)}")
    print(f"Setup: Split          : {args.split}")
    print(f"Setup: Sentences      : {args.num_sentences}")
    print(f"Setup: Start index    : {args.start_index}")
    if args.src_file and args.tgt_file:
        print(f"Setup: Source file    : {os.path.abspath(args.src_file)}")
        print(f"Setup: Target file    : {os.path.abspath(args.tgt_file)}")
    if args.beam_width:
        print(f"Setup: Beam width     : {args.beam_width}")

    print("Load: Loading vocabularies ...")
    with open(src_vocab_path, "rb") as handle:
        src_vocab = pickle.load(handle)
    with open(tgt_vocab_path, "rb") as handle:
        tgt_vocab = pickle.load(handle)
    print(f"Load: Source vocab size: {len(src_vocab)}")
    print(f"Load: Target vocab size: {len(tgt_vocab)}")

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

    print("Data: Loading requested split sentences ...")
    if (args.src_file is None) ^ (args.tgt_file is None):
        raise ValueError("--src_file and --tgt_file must be provided together.")

    if args.src_file and args.tgt_file:
        src_path = args.src_file
        tgt_path = args.tgt_file
    else:
        src_path = os.path.join(args.data_dir, f"{args.split}.{args.src_lang}.txt")
        tgt_path = os.path.join(args.data_dir, f"{args.split}.{args.tgt_lang}.txt")

    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Source split file not found: {src_path}")
    if not os.path.exists(tgt_path):
        raise FileNotFoundError(f"Target split file not found: {tgt_path}")

    src_sentences = read_txt(src_path)
    tgt_sentences = read_txt(tgt_path)
    if len(src_sentences) != len(tgt_sentences):
        raise ValueError(
            f"Line count mismatch: {src_path} has {len(src_sentences)} lines, "
            f"but {tgt_path} has {len(tgt_sentences)} lines."
        )

    total_sentences = len(src_sentences)
    print(f"Data: Loaded {total_sentences:,} sentence pairs.")

    start_index = max(0, args.start_index)
    end_index = min(total_sentences, start_index + args.num_sentences)
    if start_index >= total_sentences:
        raise IndexError(
            f"start_index {start_index} is outside the dataset size {total_sentences}."
        )

    print(f"Decode: Beginning {decoding_method.lower()} decoding ...")
    for example_idx in range(start_index, end_index):
        src_sentence = src_sentences[example_idx]
        tgt_sentence = tgt_sentences[example_idx]
        src_tensor = encode_source(src_sentence, src_vocab, None, device)
        decode_len = max_decode_len or min(200, max(50, len(tokenize(src_sentence)) * 2 + 10))
        
        if args.beam_width:
            prediction = beam_decode(model, src_tensor, tgt_vocab, decode_len, args.beam_width)
        else:
            prediction = greedy_decode(model, src_tensor, tgt_vocab, decode_len)

        print("-" * 60)
        print(f"Example {example_idx}")
        print(f"Source {args.src_lang} : {src_sentence}")
        print(f"Model  {args.tgt_lang} : {prediction}")
        print(f"Truth  {args.tgt_lang} : {tgt_sentence}")

    print("-" * 60)
    print(f"Done: Printed {end_index - start_index} example(s).")


if __name__ == "__main__":
    main()