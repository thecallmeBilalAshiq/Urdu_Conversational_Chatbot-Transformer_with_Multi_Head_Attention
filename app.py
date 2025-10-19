import torch
import torch.nn as nn
import torch.nn.functional as F
import re
import unicodedata
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import os
import math
import kagglehub
import gradio as gr

# Load vocabulary and token mappings (precomputed from your notebook)
vocab = ['<pad>', '<sos>', '<eos>', '<unk>', 'کبھی', 'کبھار', 'ہی', 'خیالی', 'پلاو', 'بناتا', 'ہوں', ...]  # Replace with full vocab from Cell 6
vocab_size = len(vocab)
token_to_id = {token: idx for idx, token in enumerate(vocab)}
id_to_token = {idx: token for token, idx in token_to_id.items()}

# Preprocess function
def preprocess_urdu_text(text):
    text = str(text)
    text = ''.join(c for c in unicodedata.normalize('NFD', text) if unicodedata.category(c) != 'Mn')
    alef_variants = r'[آأإٱ]'
    text = re.sub(alef_variants, 'ا', text)
    text = re.sub(r'ي', 'ی', text)
    text = unicodedata.normalize('NFKC', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Tokenization function
def text_to_ids(text):
    tokens = preprocess_urdu_text(text).split()[:510]
    return [token_to_id['<sos>']] + [token_to_id.get(t, token_to_id['<unk>']) for t in tokens] + [token_to_id['<eos>']]

# Model architecture (simplified from Cell 7)
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        src2, _ = self.self_attn(src, src, src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(F.relu(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None):
        tgt2, _ = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2, _ = self.multihead_attn(tgt, memory, memory, attn_mask=memory_mask, key_padding_mask=memory_key_padding_mask)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(F.relu(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt

class TransformerChatbot(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=2, num_encoder_layers=2, num_decoder_layers=2, dim_feedforward=1024, dropout=0.1, max_seq_len=512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len)
        self.encoder_layers = nn.ModuleList([TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_encoder_layers)])
        self.decoder_layers = nn.ModuleList([TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_decoder_layers)])
        self.linear = nn.Linear(d_model, vocab_size)
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None, src_padding_mask=None, tgt_padding_mask=None, memory_padding_mask=None):
        src = self.embedding(src) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        memory = src
        for layer in self.encoder_layers:
            memory = layer(memory, src_mask, src_padding_mask)

        tgt = self.embedding(tgt) * math.sqrt(self.d_model)
        tgt = self.pos_encoder(tgt)
        for layer in self.decoder_layers:
            tgt = layer(tgt, memory, tgt_mask, None, tgt_padding_mask, memory_padding_mask)

        output = self.linear(tgt)
        return output

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = TransformerChatbot(vocab_size=vocab_size, d_model=256, nhead=2, num_encoder_layers=2, num_decoder_layers=2, dropout=0.1, max_seq_len=512)
model.load_state_dict(torch.load('best_model.pth'))
model.to(device)
model.eval()

# Generate response function
def generate_square_subsequent_mask(sz):
    mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
    return mask

def generate_response(model, input_ids, max_len=50, beam_width=1):
    input_ids = torch.tensor([input_ids], dtype=torch.long).to(device)
    enc_output = model.embedding(input_ids) * math.sqrt(model.d_model)
    enc_output = model.pos_encoder(enc_output)
    memory = enc_output.transpose(0, 1)
    for layer in model.encoder_layers:
        memory = layer(memory)

    if beam_width == 1:
        tgt_ids = torch.tensor([[token_to_id['<sos>']]], dtype=torch.long).to(device)
        for _ in range(max_len):
            tgt_emb = model.embedding(tgt_ids) * math.sqrt(model.d_model)
            tgt_emb = model.pos_encoder(tgt_emb)
            tgt = tgt_emb.transpose(0, 1)
            tgt_seq_len = tgt.size(0)
            tgt_mask = generate_square_subsequent_mask(tgt_seq_len).to(device)
            output = tgt
            for layer in model.decoder_layers:
                output = layer(output, memory, tgt_mask=tgt_mask)
            output = model.linear(output[-1])
            next_token = output.argmax(-1).item()
            tgt_ids = torch.cat([tgt_ids, torch.tensor([[next_token]], dtype=torch.long).to(device)], dim=1)
            if next_token == token_to_id['<eos>']:
                break
        return ' '.join([id_to_token[id.item()] for id in tgt_ids[0][1:] if id != token_to_id['<eos>'] and id != token_to_id['<pad>']])
    else:
        beams = [(torch.tensor([[token_to_id['<sos>']]], dtype=torch.long).to(device), 0)]
        for _ in range(max_len):
            new_beams = []
            for tgt_ids, score in beams:
                tgt_emb = model.embedding(tgt_ids) * math.sqrt(model.d_model)
                tgt_emb = model.pos_encoder(tgt_emb)
                tgt = tgt_emb.transpose(0, 1)
                tgt_seq_len = tgt.size(0)
                tgt_mask = generate_square_subsequent_mask(tgt_seq_len).to(device)
                output = tgt
                for layer in model.decoder_layers:
                    output = layer(output, memory, tgt_mask=tgt_mask)
                output = model.linear(output[-1])
                probs = F.log_softmax(output, dim=-1)
                top_probs, top_idx = probs.topk(beam_width, dim=-1)
                for p, idx in zip(top_probs[0], top_idx[0]):
                    new_ids = torch.cat([tgt_ids, torch.tensor([[idx]], dtype=torch.long).to(device)], dim=1)
                    new_beams.append((new_ids, score + p.item()))
            beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_width]
            if beams[0][0][0][-1].item() == token_to_id['<eos>']:
                break
        return ' '.join([id_to_token[id.item()] for id in beams[0][0][0][1:] if id != token_to_id['<eos>'] and id != token_to_id['<pad>']])

# Chatbot function
def chatbot(input_text, decoding='greedy'):
    input_ids = text_to_ids(input_text)
    beam = 1 if decoding == 'greedy' else 3
    response = generate_response(model, input_ids, beam_width=beam)
    return response if response else "معذرت، کوئی جواب نہیں ملا۔"

# Gradio interface
css = """
textarea, .output-text { 
    direction: rtl; 
    text-align: right; 
    font-family: 'Noto Nastaliq Urdu', 'Arial', sans-serif;
}
"""
interface = gr.Interface(
    fn=chatbot,
    inputs=[gr.Textbox(label="Urdu Input", text_align="right"), gr.Radio(['greedy', 'beam'], label="Decoding")],
    outputs=gr.Textbox(label="Response", text_align="right"),
    css=css,
    live=False,
    title="Urdu Chatbot"
)

# Launch
interface.launch(share=True)  # Use share=True for a public link (if supported locally)