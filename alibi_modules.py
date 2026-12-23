import math
import torch
import torch.nn as nn


class EmbeddingNoPos(nn.Module):
    """
    Remplace la classe Embedding en supprimant le positional encoding.
    On garde les mêmes arguments dont max_length pour rester compatible.
    """
    def __init__(self, vocab_size, max_length, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)

    def forward(self, x):
        return self.embedding(x)


class MultiHeadAttentionALiBi(nn.Module):
    """
    Multi-Head Attention avec biais linéaire ALiBi.
    - causal=True  : self-attention du décodeur 
    - causal=False : self-attention bidirectionnelle de l'encodeur
    """
    def __init__(self, hidden_dim, num_heads, causal=True):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.causal = causal

        self.W_query = nn.Linear(hidden_dim, hidden_dim)
        self.W_key = nn.Linear(hidden_dim, hidden_dim)
        self.W_value = nn.Linear(hidden_dim, hidden_dim)
        self.W_out = nn.Linear(hidden_dim, hidden_dim)

        slopes = self._get_slopes(num_heads)
        self.register_buffer("slopes", slopes.view(1, num_heads, 1, 1))

    @staticmethod
    def _get_slopes(num_heads):
        i = torch.arange(1, num_heads + 1, dtype=torch.float32)
        return 2.0 ** (-8.0 * i / num_heads)

    def _build_alibi_bias(self, seq_len_q, seq_len_k, device, dtype):
        q_pos = torch.arange(seq_len_q, device=device).unsqueeze(1)  # (seq_len_q, 1)
        k_pos = torch.arange(seq_len_k, device=device).unsqueeze(0)  # (1, seq_len_k)
        
        if self.causal:
            distance = -(q_pos - k_pos).to(dtype)
        else:
            distance = -torch.abs(q_pos - k_pos).to(dtype)

        return self.slopes.to(device=device, dtype=dtype) * distance.unsqueeze(0).unsqueeze(0)

    def attention(self, queries, keys, values, mask):
        head_dim = queries.shape[-1]
        seq_len_q = queries.shape[-2]
        seq_len_k = keys.shape[-2]

        attn_scores = torch.einsum("bijk, bikl -> bijl", queries, keys.transpose(2, 3))
        attn_scores = attn_scores / math.sqrt(head_dim)

        alibi_bias = self._build_alibi_bias(
            seq_len_q, seq_len_k, attn_scores.device, attn_scores.dtype
        )
        attn_scores = attn_scores + alibi_bias

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = torch.softmax(attn_scores, dim=-1)
        return torch.einsum("bijk, bikl -> bijl", attn_weights, values)

    def forward(self, q, k, v, mask):
        batch_size, _, hidden_dim = q.shape
        assert hidden_dim == self.hidden_dim, f"hidden_dim must be {self.hidden_dim}"

        queries = self.W_query(q).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        keys = self.W_key(k).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        values = self.W_value(v).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attn_output = self.attention(queries, keys, values, mask)
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, -1, self.hidden_dim)
        return self.W_out(attn_output)