import random
import torch
import torch.nn as nn

from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD_IDX = 0

class Encoder(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=PAD_IDX
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

    def forward(self, src):

        # Calculate the actual length of each article
        src_lengths = (src != PAD_IDX).sum(dim=1).cpu()

        # Embed input articles
        embedded = self.embedding(src)

        # Exclude padding tokens from LSTM processing
        packed = pack_padded_sequence(
            embedded,
            src_lengths,
            batch_first=True,
            enforce_sorted=False
        )

        # Encode packed sequences
        packed_outputs, (hidden, cell) = self.lstm(packed)

        # Restore outputs to padded batch format
        encoder_outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=src.size(1)
        )

        return encoder_outputs, hidden, cell

class Attention(nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()

        # Transform encoder and decoder hidden states
        self.attention = nn.Linear(
            hidden_dim * 2,
            hidden_dim
        )

        # Calculate attention scores
        self.v = nn.Linear(
            hidden_dim,
            1,
            bias=False
        )

    def forward(self, decoder_hidden, encoder_outputs, src_mask):

        # Repeat decoder hidden state for every article token
        decoder_hidden = decoder_hidden.unsqueeze(1).repeat(
            1,
            encoder_outputs.size(1),
            1
        )

        # Combine encoder and decoder hidden states
        energy = torch.tanh(
            self.attention(
                torch.cat(
                    (decoder_hidden, encoder_outputs),
                    dim=2
                )
            )
        )

        # Calculate attention scores
        scores = self.v(energy).squeeze(2)

        # Mask padding positions so they receive no attention
        scores = scores.masked_fill(
            src_mask == 0,
            -1e10
        )

        # Convert scores into attention weights
        attention_weights = torch.softmax(scores, dim=1)

        # Calculate weighted context vector
        context = torch.bmm(
            attention_weights.unsqueeze(1),
            encoder_outputs
        ).squeeze(1)

        return context, attention_weights


class Decoder(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim, attention):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=PAD_IDX
        )

        self.attention = attention

        # LSTMCell processes one headline token at a time
        self.lstm = nn.LSTMCell(
            embedding_dim + hidden_dim,
            hidden_dim
        )

        # Predict the next word using hidden state, context, and embedding
        self.fc = nn.Linear(
            hidden_dim * 2 + embedding_dim,
            vocab_size
        )

        self.dropout = nn.Dropout(0.3)

    def forward(self, input_token, hidden, cell, encoder_outputs, src_mask):

        # Embed the current input token
        embedded = self.dropout(
            self.embedding(input_token)
        )

        # Calculate attention context
        context, attention_weights = self.attention(
            hidden,
            encoder_outputs,
            src_mask
        )

        # Update decoder hidden and cell states
        lstm_input = torch.cat(
            (embedded, context),
            dim=1
        )

        hidden, cell = self.lstm(
            lstm_input,
            (hidden, cell)
        )

        # Predict the next headline token
        prediction = self.fc(
            torch.cat(
                (hidden, context, embedded),
                dim=1
            )
        )

        return prediction, hidden, cell, attention_weights

class Seq2Seq(nn.Module):

    def __init__(self, encoder, decoder):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder

    def forward(self, src, trg, teacher_forcing_ratio=0.5):

        batch_size = src.size(0)
        trg_len = trg.size(1)
        vocab_size = self.decoder.fc.out_features

        # Create a mask to identify non-padding article tokens
        src_mask = (src != PAD_IDX)

        # Encode the input articles
        encoder_outputs, hidden, cell = self.encoder(src)

        # Use the final encoder states to initialize the decoder
        hidden = hidden[-1]
        cell = cell[-1]

        # Store predictions for every headline position
        outputs = torch.zeros(
            batch_size,
            trg_len,
            vocab_size,
            device=src.device
        )

        # Start with the <sos> token
        input_token = trg[:, 0]

        # Generate the headline one token at a time
        for t in range(1, trg_len):

            prediction, hidden, cell, attention_weights = self.decoder(
                input_token,
                hidden,
                cell,
                encoder_outputs,
                src_mask
            )

            outputs[:, t, :] = prediction

            # Decide whether to use the actual or predicted next token
            teacher_force = random.random() < teacher_forcing_ratio

            predicted_token = prediction.argmax(1)

            input_token = (
                trg[:, t] if teacher_force else predicted_token
            )

        return outputs
