"""
In this script we are going to train a Sequence to Sequence model for machine translation

Usage
-----
python train.py [options]

Example
-------
python train.py \\
    --data_dir /project/ling22800/common/mt/data/en-de \\
    --split train \\
    --src_lang de --tgt_lang en \\
    --epochs 20 --batch_size 128 --lr 1e-3 \\
    --embed_dim 256 --hidden_dim 512 --num_layers 2 --dropout 0.3 \\
    --model_name checkpoints

See the argparse section at the bottom of this script for more information about specific arguments.
"""

import argparse
import os
import pickle
import time

import torch
import torch.nn as nn

from dataloader import get_dataloaders, PAD_IDX
from model import Seq2Seq

# The following function calculates the teacher forcing ration for a given epoch,
# depending on what the start and end teacher forcing ratios should be.
# You will need to use this in your training function
def teacher_forcing_for_epoch(epoch: int, total_epochs: int,
                              tf_start: float, tf_end: float = None) -> float:
    """Compute teacher-forcing ratio for the current epoch.

    If tf_end is None, this returns a constant tf_start.
    Otherwise, returns linear decay from tf_start to tf_end over training.
    """
    if tf_end is None:
        return tf_start
    if total_epochs <= 1:
        return tf_end
    progress = (epoch - 1) / (total_epochs - 1)
    return tf_start + (tf_end - tf_start) * progress


# The following function saves the model.  It is used in the training loop below to save the model
# at given checkpoints and at the end of training.
def save_model(path, model, epoch, params, train_loss=None):
    payload = {"epoch": epoch, "model_state_dict": model.state_dict(), "params": params}
    if train_loss is not None:
        payload["train_loss"] = train_loss
    torch.save(payload, path)

# The following is the training function.  You will need to completed this function
def train(args, device, train_loader, params):
    print("\nStarting training")

    t_total_start = time.time()

    target_vocab_size = params["tgt_vocab_size"]
    source_vocab_size = params["src_vocab_size"]


    # TODO: Define the model.  Be sure to call it 'model' and use the class you completed in
    # the model.py file, with the appropriate arguments.
    

    # TODO: Define your optimizer and loss functions.

    

    for epoch in range(1, args.epochs + 1):

        

        print(f"\nEpoch {epoch:03d}/{args.epochs} " + "-" * 40)
        t0 = time.time()
        model.train()

        # TODO: Calculate the teacher forcing ratio for this epoch

        

        total_loss = 0.0
        num_batches = len(train_loader)

        for batch_idx, (src, tgt, _src_lens, _tgt_lens) in enumerate(train_loader, 1):
            #src is the source sentence batch, of shape (batch_size, src_len)
            #tgt is the target sentence batch, of shape (batch_size, tgt_len)



            # TODO: zero the gradients and run the source batch through the model.


            # The following code will reshape this 
            # into the right shape for calculating the loss
            output_flat = output[:, 1:].reshape(-1, output.size(-1))
            tgt_flat = tgt[:, 1:].reshape(-1)

            # TODO: Calculate the loss and backpropagate. Perform one optimization step.
            # If you apply gradient clipping, you should do this after loss.backward() 
            # and before optimizer.step()


            total_loss += loss.item()

            # Every 50 batches, the following code will print an update 
            if batch_idx % 50 == 0 or batch_idx == num_batches:
                avg_so_far = total_loss / batch_idx
                elapsed = time.time() - t0
                print(
                    f"  Train Batch {batch_idx:>4}/{num_batches}  "
                    f"Batch Loss: {loss.item():.4f}  "
                    f"Avg Loss: {avg_so_far:.4f}  "
                    f"Elapsed: {elapsed:.1f}s"
                )

        # After each epoch, the following code will print an update.
        train_loss = total_loss / num_batches
        t_train = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"Train Loss: {train_loss:.4f}  "
            f"(epoch time {t_train:.1f}s)"
        )

    final_path = os.path.join(args.model_name, "final_model.pt")
    # TODO: You will now need to save your model at the path above.  YOu can use the save_model function

    
    # Print a final update
    t_total = time.time() - t_total_start
    print("\n" + "=" * 60)
    print(f"Training complete in {t_total:.1f}s.")
    print(f"Final model saved to : {os.path.abspath(final_path)}")
    print(f"Artifacts saved to   : {os.path.abspath(args.model_name)}")
    print("=" * 60)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a Seq2Seq model for machine translation (Multi30k).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--data_dir", type=str, required=True, help="Path to data directory containing <split>.<lang>.txt files")
    parser.add_argument("--split", type=str, default="train", help="Dataset split to load, e.g. train, val, or test_2016_flickr")
    parser.add_argument("--src_lang", type=str, required=True, help="Source language code")
    parser.add_argument("--tgt_lang", type=str, required=True, help="Target language code")
    parser.add_argument("--min_freq", type=int, default=2, help="Minimum token frequency for vocabulary inclusion")
    parser.add_argument("--max_vocab_size", type=int, default=None, help="Maximum vocabulary size (default: unlimited)")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument("--embed_dim", type=int, default=256, help="Token embedding dimension")
    parser.add_argument("--hidden_dim", type=int, default=512, help="RNN hidden state dimension")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of stacked recurrent layers")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout probability")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="Minibatch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--clip", type=float, default=1.0, help="Gradient clipping max norm")
    parser.add_argument("--teacher_forcing", type=float, default=1.0, help="Teacher forcing ratio at epoch 1")
    parser.add_argument("--teacher_forcing_end", type=float, default=0.5, help="Optional teacher forcing ratio at final epoch (linear decay)")
    parser.add_argument("--model_name", type=str, default="checkpoints", help="Name of folder to save model artifacts")

    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  Seq2Seq Machine Translation for Multi30k DAtaset")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device        : {device}")
    print(f"Source lang   : {args.src_lang}")
    print(f"Target lang   : {args.tgt_lang}")
    print(f"Epochs        : {args.epochs}")
    print(f"Batch size    : {args.batch_size}")
    print(f"Learning rate : {args.lr}")
    print(f"Hidden dim    : {args.hidden_dim}")
    print(f"Embed dim     : {args.embed_dim}")
    print(f"Num layers    : {args.num_layers}")
    print(f"Bidirectional : True")
    print(f"Dropout       : {args.dropout}")
    if args.teacher_forcing_end is None:
        print(f"Teacher force : {args.teacher_forcing:.3f} (constant)")
    else:
        print(
            f"Teacher force : {args.teacher_forcing:.3f} -> "
            f"{args.teacher_forcing_end:.3f} (linear decay)"
        )
    print(f"Model dir     : {args.model_name}")
    print("-" * 60)

    os.makedirs(args.model_name, exist_ok=True)
    print(f"Model directory ready: {os.path.abspath(args.model_name)}")

    print("\nLoading and tokenising training dataset")
    t_data = time.time()
    train_loader, src_vocab, tgt_vocab = get_dataloaders(
        data_dir=args.data_dir,
        src_lang=args.src_lang,
        tgt_lang=args.tgt_lang,
        split=args.split,
        batch_size=args.batch_size,
        min_freq=args.min_freq,
        max_vocab_size=args.max_vocab_size,
        num_workers=args.num_workers,
    )
    print(f"Data loaded in {time.time() - t_data:.1f}s")
    print(f"Source vocabulary size : {len(src_vocab):,}")
    print(f"Target vocabulary size : {len(tgt_vocab):,}")
    print(f"Training batches       : {len(train_loader)}  ({len(train_loader.dataset):,} sentence pairs)")

    print("\nSaving vocabularies ...")
    with open(os.path.join(args.model_name, "src_vocab.pkl"), "wb") as fh:
        pickle.dump(src_vocab, fh)
    print("src_vocab.pkl saved.")
    with open(os.path.join(args.model_name, "tgt_vocab.pkl"), "wb") as fh:
        pickle.dump(tgt_vocab, fh)
    print("tgt_vocab.pkl saved.")

    params = vars(args).copy()
    params["bidirectional"] = True
    params["src_vocab_size"] = len(src_vocab)
    params["tgt_vocab_size"] = len(tgt_vocab)
    with open(os.path.join(args.model_name, "params.pkl"), "wb") as fh:
        pickle.dump(params, fh)
    print("params.pkl saved.")

    train(args, device, train_loader, params)


if __name__ == "__main__":
    main()
