import random
import torch
import torch.nn as nn


class Seq2Seq(nn.Module):


    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        device: torch.device,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = True
        self.tgt_vocab_size = tgt_vocab_size
        self.device = device

        ## TODO: Define layers for the model here.


    def encode(self, src: torch.Tensor):

        # TODO: Implement the encoding step.  This should run the input tensor through
        # the embedding layer and GRU.  At the end of this function, we will return the 
        # outputs and the hidden layer


        # Since our GRU is bidirectional, we need to combine the forward and backward
        # hidden states.  Presuming that your hidden output above is called hidden, the following
        # code will do this reshaping.
        batch_size = hidden.size(1)
        hidden = hidden.view(self.num_layers, 2, batch_size, self.hidden_dim)
        forward_hidden = hidden[:, 0]
        backward_hidden = hidden[:, 1]
        hidden = torch.cat((forward_hidden, backward_hidden), dim=2)

        # TODO: Now that the hidden states are combined you need to pass the  
        # hidden layer through an activation function.  You should use tanh here (torch.tanh)

        return outputs, hidden

    def decode_step(self, token: torch.Tensor, hidden: torch.Tensor):

        # TODO: Implement a single decoding step.  This will take the previous token and hidden state
        # and run them through the decode. You will need to run the token first through the 
        # target embedding layer and the dropout layer. Then run the embedding, along with the hidden
        # state through the decoder GRU.
        # Finally, pass the output of the GRU through the fully connected layer.
        # Retrun the hidden layer from the GRU and the output of the fully connected layer

        # Note: the output of the GRU will be of shape (batch_size, 1, hidden_dim) since we are only passing in a single token at a time. 
        #  You will need to squeeze this using output.squeeze(1) before passing it to the fully connected layer.
        pass


    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                teacher_forcing_ratio: float = 0.5) -> torch.Tensor:
        """
        Parameters
        ----------
        src                  : (batch, src_len)
        tgt                  : (batch, tgt_len)
        teacher_forcing_ratio: probability of using true previous token

        Returns
        -------
        outputs : (batch, tgt_len, tgt_vocab_size)
                  outputs[:, 0, :] is always zeros (no prediction for <sos>)
        """
        batch_size, tgt_len = tgt.size()
        outputs = torch.zeros(batch_size, tgt_len, self.tgt_vocab_size,
                              device=self.device)

        # TODO: Run the source through the encoder defined above.  
        # This will give you the encoder outputs and the initial hidden state for the decoder.
        # We do not care about the encoder output, only the hidden state.


        # Seed the decoder with <sos>.  We need to start the decoding process with the <sos> token,
        # to indicate the start of the target langauge sentence
        input_token = tgt[:, 0]

        # Decode one token at a time: store the prediction for this step, then
        # either feed the true previous target token (teacher forcing) or the
        # model's own best prediction into the next decoding step.
        for t in range(1, tgt_len):
            logits, hidden = self.decode_step(input_token, hidden)
            outputs[:, t] = logits
            use_teacher = random.random() < teacher_forcing_ratio
            input_token = tgt[:, t] if use_teacher else logits.argmax(dim=1)

        return outputs
