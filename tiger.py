import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import NamedTuple, Optional, Dict, Tuple

# =========================================================================
# 1. 基础输出结构定义
# =========================================================================
class TigerOutput(NamedTuple):
    logits: torch.Tensor
    loss: Optional[torch.Tensor]

class TigerGenerationOutput(NamedTuple):
    sem_ids: torch.Tensor
    log_probas: torch.Tensor

# =========================================================================
# 2. 独立实现的底层组件 (替代 genrec.modules)
# =========================================================================
class RMSNorm(nn.Module):
    """纯 PyTorch 实现的 Root Mean Square Normalization"""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x

class SemIdEmbedding(nn.Module):
    """语义 ID 嵌入层：将 Codebook 中的多维离散 ID 映射为稠密向量"""
    def __init__(self, num_embeddings: int, sem_ids_dim: int, embeddings_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.sem_ids_dim = sem_ids_dim
        # 计算平铺后的总词表大小 (+1 作为容错/Pad)
        self.vocab_size = num_embeddings * sem_ids_dim + 1
        self.emb = nn.Embedding(self.vocab_size, embeddings_dim)

    def forward(self, input_ids: torch.Tensor, token_type_ids: torch.Tensor) -> torch.Tensor:
        # 将二维特征平铺到一维词表空间: flat_id = type_id * codebook_size + input_id
        mapped_ids = token_type_ids * self.num_embeddings + input_ids
        return self.emb(mapped_ids)

# =========================================================================
# 3. Trie 树约束解码辅助函数 (保持不变，最高效的 GPU 实现)
# =========================================================================
def build_tensor_trie(valid_item_ids: torch.Tensor, codebook_size: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
    root = {}
    flat_seqs = valid_item_ids.view(-1, valid_item_ids.size(-1)) if valid_item_ids.dim() == 3 else valid_item_ids
    if flat_seqs.dim() == 1: flat_seqs = flat_seqs.unsqueeze(0)

    for seq in flat_seqs.tolist():
        node = root
        for tok in seq:
            if tok not in node:
                node[tok] = {}
            node = node[tok]
        node['is_end'] = True

    node_list = [root]
    node_id_map = {id(root): 0}
    queue = [root]

    while queue:
        next_queue = []
        for node in queue:
            for tok, child in node.items():
                if tok == 'is_end': continue
                if id(child) not in node_id_map:
                    node_id_map[id(child)] = len(node_list)
                    node_list.append(child)
                    next_queue.append(child)
        queue = next_queue

    num_nodes = len(node_list)
    children_mask = torch.zeros(num_nodes, codebook_size, dtype=torch.bool)
    transition = torch.zeros(num_nodes, codebook_size, dtype=torch.int32)
    dead_id = num_nodes

    for node_idx, node in enumerate(node_list):
        for tok, child in node.items():
            if tok != 'is_end' and 0 <= tok < codebook_size:
                children_mask[node_idx, tok] = True
                transition[node_idx, tok] = node_id_map[id(child)]

    children_mask = torch.cat([children_mask, torch.zeros(1, codebook_size, dtype=torch.bool)], dim=0)
    transition = torch.cat([transition, torch.full((1, codebook_size), dead_id, dtype=torch.int32)], dim=0)

    return children_mask, transition, num_nodes


# =========================================================================
# 4. TIGER 模型核心架构
# =========================================================================
class Tiger(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        attn_dim: int,
        dropout: float,
        num_heads: int,
        n_layers: int,
        num_item_embeddings: int,
        num_user_embeddings: int,
        sem_id_dim: int,
    ) -> None:
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.attn_dim = attn_dim
        self.sem_id_dim = sem_id_dim
        self.num_item_embeddings = num_item_embeddings
        self.use_proj = (attn_dim != embedding_dim)
        self.vocab_size = num_item_embeddings * sem_id_dim + 1

        # Embeddings
        self.bos_embedding = nn.Parameter(torch.randn(embedding_dim))
        self.sem_id_embedding = SemIdEmbedding(num_item_embeddings, sem_id_dim, embedding_dim)
        self.user_id_embedding = nn.Embedding(num_user_embeddings, embedding_dim)

        # Norms & Dropout
        self.norm = RMSNorm(embedding_dim)
        self.norm_context = RMSNorm(embedding_dim)
        self.drop = nn.Dropout(p=dropout)

        # 维度映射 (如果不一致)
        if self.use_proj:
            self.in_proj = nn.Linear(embedding_dim, attn_dim, bias=False)
            self.in_proj_context = nn.Linear(embedding_dim, attn_dim, bias=False)

        # 核心：使用 PyTorch 原生的 Transformer
        self.transformer = nn.Transformer(
            d_model=attn_dim,
            nhead=num_heads,
            num_encoder_layers=n_layers // 2,
            num_decoder_layers=n_layers // 2,
            dim_feedforward=attn_dim * 4,
            dropout=dropout,
            batch_first=True,  # 确保输入维度为 (Batch, SeqLen, Dim)
            norm_first=True    # Pre-Norm 结构，有助于深层网络稳定训练
        )
        self.output_head = nn.Linear(attn_dim, self.vocab_size, bias=False)

        # 缓存
        self._trie_children_mask: Optional[torch.Tensor] = None
        self._trie_transition: Optional[torch.Tensor] = None

    def forward(
        self,
        user_input_ids: torch.Tensor,
        item_input_ids: torch.Tensor,
        token_type_ids: torch.Tensor,
        target_input_ids: Optional[torch.Tensor] = None,
        target_token_type_ids: Optional[torch.Tensor] = None,
        seq_mask: Optional[torch.Tensor] = None,
    ) -> TigerOutput:
        
        device = item_input_ids.device
        B = item_input_ids.shape[0]
        seq_mask = seq_mask if seq_mask is not None else torch.ones_like(item_input_ids)

        # 1. 编码上下文 (User + Item)
        user_emb = self.user_id_embedding(user_input_ids)
        item_emb = self.sem_id_embedding(item_input_ids, token_type_ids)
        encoder_input = torch.cat([user_emb, item_emb], dim=1)

        # 生成 Encoder Mask: 1 视为忽略(被 Mask)，0 视为有效
        # PyTorch 的 key_padding_mask 要求忽略的位置为 True
        f_mask = ~torch.cat([torch.ones((B, 1), dtype=seq_mask.dtype, device=device), seq_mask], dim=1).bool()

        # 2. 解码器输入组装 (BOS + Target)
        if target_input_ids is not None:
            target_emb = self.sem_id_embedding(target_input_ids, target_token_type_ids)
            decoder_input = torch.cat([self.bos_embedding.repeat(B, 1, 1), target_emb], dim=1)
        else:
            decoder_input = self.bos_embedding.repeat(B, 1, 1)

        # 3. 归一化与特征投影
        encoder_input = self.drop(self.norm_context(encoder_input))
        decoder_input = self.drop(self.norm(decoder_input))
        if self.use_proj:
            encoder_input = self.in_proj_context(encoder_input)
            decoder_input = self.in_proj(decoder_input)

        # 4. 生成因果掩码 (Causal Mask) 防止解码器看到未来的信息
        causal_mask = nn.Transformer.generate_square_subsequent_mask(decoder_input.shape[1], device=device)

        # 5. Transformer 前向传播
        decoder_out = self.transformer(
            src=encoder_input,
            tgt=decoder_input,
            tgt_mask=causal_mask,
            src_key_padding_mask=f_mask,
            memory_key_padding_mask=f_mask,
        )
        
        logits = self.output_head(decoder_out)
        
        # 6. 计算损失
        loss = None
        if target_input_ids is not None and target_input_ids.shape[1] == self.sem_id_dim:
            # 错位对齐预测：用 t 步的输出预测 t+1 步的 Token
            loss_logits = logits[:, :-1, :]
            target_vocab_ids = target_token_type_ids * self.num_item_embeddings + target_input_ids
            
            loss_all = F.cross_entropy(
                loss_logits.reshape(-1, loss_logits.size(-1)),
                target_vocab_ids.reshape(-1),
                reduction="none"
            ).reshape(B, -1)
            loss = loss_all.sum(dim=1).mean()

        return TigerOutput(logits=logits, loss=loss)

    # =========================================================================
    # 生成相关方法 (Beam Search)
    # =========================================================================
    def _encode_context(self, user_input_ids, item_input_ids, token_type_ids, seq_mask) -> Tuple[torch.Tensor, torch.Tensor]:
        user_emb = self.user_id_embedding(user_input_ids)
        item_emb = self.sem_id_embedding(item_input_ids, token_type_ids)
        encoder_input = torch.cat([user_emb, item_emb], dim=1)
        
        f_mask = ~torch.cat([torch.ones((seq_mask.size(0), 1), device=seq_mask.device), seq_mask], dim=1).bool()
        
        encoder_input = self.drop(self.norm_context(encoder_input))
        if self.use_proj:
            encoder_input = self.in_proj_context(encoder_input)
            
        memory = self.transformer.encoder(encoder_input, src_key_padding_mask=f_mask)
        return memory, f_mask

    def _decode_step(self, memory, memory_mask, tgt_ids, tgt_type) -> torch.Tensor:
        B = memory.size(0)
        if tgt_ids is None:
            decoder_input = self.bos_embedding.repeat(B, 1, 1)
        else:
            target_emb = self.sem_id_embedding(tgt_ids, tgt_type)
            decoder_input = torch.cat([self.bos_embedding.repeat(B, 1, 1), target_emb], dim=1)

        decoder_input = self.drop(self.norm(decoder_input))
        if self.use_proj:
            decoder_input = self.in_proj(decoder_input)

        causal_mask = nn.Transformer.generate_square_subsequent_mask(decoder_input.shape[1], device=decoder_input.device)
        decoder_out = self.transformer.decoder(
            tgt=decoder_input,
            memory=memory,
            tgt_mask=causal_mask,
            memory_key_padding_mask=memory_mask,
        )
        logits = self.output_head(decoder_out)
        return logits[:, -1, :]

    def generate(
        self, user_input_ids, item_input_ids, token_type_ids,
        seq_mask=None, temperature=0.2, n_top_k_candidates=10,
        valid_item_ids=None, use_trie=True
    ) -> TigerGenerationOutput:
        
        B, K, device = user_input_ids.size(0), n_top_k_candidates, user_input_ids.device
        NIE = self.num_item_embeddings

        # 1. 一次性编码 Context 并为 Beam Search 扩展维度
        memory, memory_mask = self._encode_context(user_input_ids, item_input_ids, token_type_ids, seq_mask)
        memory = memory.unsqueeze(1).expand(-1, K, -1, -1).reshape(B * K, memory.size(1), -1)
        memory_mask = memory_mask.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)

        beam_seqs = torch.empty(B, K, 0, dtype=torch.long, device=device)
        beam_logps = torch.zeros(B, K, device=device)
        beam_seq_encoded = torch.zeros(B, K, dtype=torch.long, device=device)

        if use_trie and valid_item_ids is not None:
            if self._trie_children_mask is None:
                c_mask, trans, _ = build_tensor_trie(valid_item_ids, NIE)
                self._trie_children_mask = c_mask.to(device)
                self._trie_transition = trans.to(device).long()
            beam_node_ids = torch.zeros(B, K, dtype=torch.long, device=device)

        R = 6
        KK = min(K * R, NIE)

        # 2. 自回归解码
        for step in range(self.sem_id_dim):
            tgt_ids = beam_seqs.view(B * K, -1)
            if tgt_ids.numel() == 0:
                tgt_ids_, tgt_type_ = None, None
            else:
                tgt_ids_ = tgt_ids
                tgt_type_ = torch.arange(tgt_ids.size(1), device=device).unsqueeze(0).expand(B * K, -1)

            logits = self._decode_step(memory, memory_mask, tgt_ids_, tgt_type_)
            vocab_offset = step * NIE

            # 3. Trie 树强制约束 (合法节点外的概率置为负无穷)
            if use_trie and valid_item_ids is not None:
                flat_node_ids = beam_node_ids.view(B * K)
                valid_mask = self._trie_children_mask[flat_node_ids]
                legal_mask = torch.zeros(B * K, logits.size(-1), dtype=torch.bool, device=device)
                legal_mask[:, vocab_offset:vocab_offset + NIE] = valid_mask
                logits = logits.masked_fill(~legal_mask, -1e32)
            else:
                mask = torch.full_like(logits, float('-inf'))
                mask[:, vocab_offset:vocab_offset + NIE] = 0
                logits = logits + mask

            log_probs = torch.log_softmax(logits / temperature, dim=-1)
            cand_logp, cand_token = torch.topk(log_probs, k=KK, dim=-1)
            cand_token = cand_token - vocab_offset
            cand_logp = cand_logp.view(B, K, KK)
            cand_token = cand_token.view(B, K, KK)

            total_logp = (beam_logps.unsqueeze(-1) + cand_logp).view(B, -1)
            total_tok = cand_token.view(B, -1)
            total_src = torch.arange(K, device=device).view(1, K, 1).expand(B, K, KK).reshape(B, -1)

            parent_enc = beam_seq_encoded.unsqueeze(-1).expand(B, K, KK).reshape(B, -1)
            cand_enc = parent_enc * NIE + total_tok

            sorted_scores, sort_idx = total_logp.sort(descending=True)
            sorted_tok = torch.gather(total_tok, 1, sort_idx)
            sorted_src = torch.gather(total_src, 1, sort_idx)
            sorted_enc = torch.gather(cand_enc, 1, sort_idx)

            new_beam_seqs = torch.zeros(B, K, step + 1, dtype=torch.long, device=device)
            new_beam_logps = torch.full((B, K), -1e32, device=device)
            new_beam_seq_encoded = torch.zeros(B, K, dtype=torch.long, device=device)
            if use_trie and valid_item_ids is not None:
                new_beam_node_ids = torch.zeros(B, K, dtype=torch.long, device=device)

            # 4. Beam去重逻辑 (向量化转CPU列表遍历提速)
            for b in range(B):
                enc_list = sorted_enc[b].tolist()
                seen = set()
                picks = []
                for j in range(len(enc_list)):
                    if len(picks) >= K: break
                    if enc_list[j] not in seen:
                        seen.add(enc_list[j])
                        picks.append(j)

                n_picks = len(picks)
                if n_picks == 0: continue

                pick_idx = torch.tensor(picks, dtype=torch.long, device=device)
                parent_beams = sorted_src[b][pick_idx]

                if step > 0:
                    new_beam_seqs[b, :n_picks, :step] = beam_seqs[b][parent_beams]
                new_beam_seqs[b, :n_picks, step] = sorted_tok[b][pick_idx]
                new_beam_logps[b, :n_picks] = sorted_scores[b][pick_idx]
                new_beam_seq_encoded[b, :n_picks] = sorted_enc[b][pick_idx]
                
                if use_trie and valid_item_ids is not None:
                    parent_nids = beam_node_ids[b][parent_beams]
                    child_toks = sorted_tok[b][pick_idx]
                    new_beam_node_ids[b, :n_picks] = self._trie_transition[parent_nids, child_toks]

            beam_seqs = new_beam_seqs
            beam_logps = new_beam_logps
            beam_seq_encoded = new_beam_seq_encoded
            if use_trie and valid_item_ids is not None:
                beam_node_ids = new_beam_node_ids

        return TigerGenerationOutput(sem_ids=beam_seqs, log_probas=beam_logps)
    
if __name__ == '__main__':

    from rqvae_dataset import TigerDataset, tiger_collate_fn
    from torch.utils.data import DataLoader
    
    # 获取设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. 初始化数据集 (注意这里的参数要和你实际写的 TigerDataset 匹配)
    dataset = TigerDataset(
        root="../genrec/dataset/amazon", 
        rqvae_path="rqvae_model_weights.pth", 
        device=device
    )
    dataloader = DataLoader(dataset, batch_size=32, collate_fn=tiger_collate_fn)

    # 2. 补全模型初始化的必须参数，并移动到相同设备 (GPU)
    model = Tiger(
        embedding_dim=128,
        attn_dim=512,
        dropout=0.1,
        num_heads=4,
        n_layers=4,
        num_item_embeddings=256,
        num_user_embeddings=2000,
        sem_id_dim=6
    ).to(device)

    # 3. 必须切换到评估模式 (关闭 Dropout 等)
    model.eval()

    # 获取一个 Batch
    batch = next(iter(dataloader))
    
    # 确保 batch 里的张量都在目标设备上
    batch = {k: v.to(device) for k, v in batch.items()}

    print("开始生成测试...")
    # 4. 必须开启 inference_mode 避免 OOM 显存溢出
    with torch.inference_mode():
        # 5. 显式提取 generate 需要的参数，避免把 target 也传进去
        model_output = model.generate(
            user_input_ids=batch["user_input_ids"],
            item_input_ids=batch["item_input_ids"],
            token_type_ids=batch["token_type_ids"],
            seq_mask=batch["seq_mask"],
            use_trie=False, # 测试时如果没有准备好 valid_item_ids，先将 Trie 约束关掉
            n_top_k_candidates=5 # 测试生成 5 个候选
        )
        
    print(f"生成的 Semantic IDs 形状: {model_output.sem_ids.shape}") # 预期 (Batch, K, 3)
    print(f"生成的 Log Probas 形状: {model_output.log_probas.shape}")
    print(model_output)