import torch
from dataloader import EOS_IDX, SOS_IDX, tokenize


def ids_to_sentence(token_ids, vocab):
    """
    Convert token IDs to sentence string.
    
    Parameters
    ----------
    token_ids : list or torch.Tensor
        Token indices to convert
    vocab : Vocab
        Vocabulary object with idx2word mapping
    
    Returns
    -------
    str
        Decoded sentence
    """
    words = []
    for token_id in token_ids:
        if token_id == EOS_IDX:
            break
        token = vocab.idx2word.get(token_id, "<unk>")
        if token in {"<pad>", "<sos>"}:
            continue
        words.append(token)
    return " ".join(words)


def encode_source(sentence, src_vocab, max_len, device):
    """
    Encode source sentence to tensor.
    
    Parameters
    ----------
    sentence : str
        Source sentence to encode
    src_vocab : Vocab
        Source vocabulary
    max_len : int or None
        Optional maximum sequence length for truncation. If None, no truncation.
    device : torch.device
        Device to place tensor on
    
    Returns
    -------
    torch.Tensor
        (1, seq_len) encoded sentence tensor with SOS and EOS tokens
    """
    tokens = tokenize(sentence)
    if max_len is not None:
        tokens = tokens[:max_len]
    indices = [SOS_IDX] + src_vocab.encode(tokens) + [EOS_IDX]
    tensor = torch.tensor(indices, dtype=torch.long, device=device).unsqueeze(0)
    return tensor


def greedy_decode(model, src_tensor, tgt_vocab, max_decode_len):
    """
    Generate translation using greedy decoding (always pick highest probability token).
    
    Parameters
    ----------
    model : Seq2Seq
        The encoder-decoder model
    src_tensor : torch.Tensor
        (batch_size, src_len) encoded source sentence
    tgt_vocab : Vocab
        Target vocabulary
    max_decode_len : int
        Maximum decoding length
    
    Returns
    -------
    str
        Decoded sentence
    """
    model.eval()
    with torch.no_grad():
        _, hidden = model.encode(src_tensor)
        input_token = torch.tensor([SOS_IDX], dtype=torch.long)
        generated = []

        for _ in range(max_decode_len):
            logits, hidden = model.decode_step(input_token, hidden)
            next_token = logits.argmax(dim=1)
            next_token_id = next_token.item()
            if next_token_id == EOS_IDX:
                break
            generated.append(next_token_id)
            input_token = next_token

    return ids_to_sentence(generated, tgt_vocab)


def beam_decode(model, src_tensor, tgt_vocab, max_decode_len, beam_width=3, length_penalty=None):
    """
    Generate translation using beam search decoding.
    
    Parameters
    ----------
    model : Seq2Seq
        The encoder-decoder model
    src_tensor : torch.Tensor
        (batch_size, src_len) encoded source sentence
    tgt_vocab : Vocab
        Target vocabulary
    max_decode_len : int
        Maximum decoding length
    beam_width : int
        Number of beams to maintain (default: 3)
    length_penalty : float or None
        Deprecated and ignored. Beam ranking is always length-normalized.
    
    Returns
    -------
    str
        Best decoded sentence
    """
    model.eval()
    device = src_tensor.device
    

    with torch.no_grad():

        # TODO: FOR EXTRA CREDIT
        # Implement a beam search algorithm for decoding.
        # You will need to delete the line below

        raise NotImplementedError