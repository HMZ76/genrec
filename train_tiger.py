import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from rqvae_dataset import TigerDataset, tiger_collate_fn
from tiger import Tiger
from tqdm import tqdm


import math
import torch
from tqdm import tqdm

def evaluate(model, dataloader, device, k=10, valid_item_ids=None):
    """
    针对 TIGER (生成式推荐) 的正确评估函数
    """
    model.eval()
    total_recall = 0.0
    total_ndcg = 0.0
    num_samples = 0

    # 使用 inference_mode 可以进一步降低 Beam Search 的显存消耗
    with torch.inference_mode():
        # 添加 tqdm 进度条方便观察
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            batch = {key: val.to(device) for key, val in batch.items()}
            
            B = batch["user_input_ids"].size(0)
            
            # 1. 使用 Beam Search 生成 Top-K 的候选序列
            # 输出的 sem_ids 形状为: (B, K, sem_id_dim)
            output = model.generate(
                user_input_ids=batch["user_input_ids"],
                item_input_ids=batch["item_input_ids"],
                token_type_ids=batch["token_type_ids"],
                seq_mask=batch["seq_mask"],
                n_top_k_candidates=k,
                valid_item_ids=valid_item_ids, 
                use_trie=(valid_item_ids is not None) # 如果有合法 ID 库，强制开启 Trie 约束
            )
            
            generated_sem_ids = output.sem_ids  # (B, K, 3)
            target_sem_ids = batch["target_input_ids"]  # 真实的目标序列, (B, 3)
            
            # 2. 序列匹配判定
            # 我们需要检查 generated_sem_ids 中是否有与 target_sem_ids 完全一样的序列
            # 先把 target 扩充一个维度变成 (B, 1, 3)，方便利用广播机制比较
            # == 操作后得到 (B, K, 3) 的布尔张量，all(dim=2) 表示 3 个 Code 必须全量匹配才算对
            matches = (generated_sem_ids == target_sem_ids.unsqueeze(1)).all(dim=2) # 形状: (B, K)
            
            # 3. 计算 Recall 和 NDCG
            for i in range(B):
                # 找出匹配成功的索引位置 (Rank)
                # match_positions 是一个包含 True 所在位置的列表
                match_positions = matches[i].nonzero(as_tuple=True)[0]
                
                if len(match_positions) > 0:
                    # 取第一个命中的位置作为排名 (0-indexed)
                    rank = match_positions[0].item()
                    
                    total_recall += 1.0
                    total_ndcg += 1.0 / math.log2(rank + 2.0) # rank 从 0 开始，所以加 2
                    
            num_samples += B

    avg_recall = total_recall / num_samples if num_samples > 0 else 0.0
    avg_ndcg = total_ndcg / num_samples if num_samples > 0 else 0.0
    
    return avg_recall, avg_ndcg
def main():
    # ========================
    # 1. 配置与设备
    # ========================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ========================
    # 2. 数据加载
    # ========================
    train_dataset = TigerDataset(
        root="../genrec/dataset/amazon",
        rqvae_path="rqvae_model_weights.pth",
        train_test_split='train',
        device=device
    )
    dataloader = DataLoader(
        train_dataset,
        batch_size=128,
        shuffle=True,
        collate_fn=tiger_collate_fn,
        num_workers=0  # 避免 DataLoader 中使用多进程导致 CUDA context 问题
    )

    val_dataset = TigerDataset(
        root="../genrec/dataset/amazon",
        rqvae_path="rqvae_model_weights.pth",
        train_test_split='valid',
        device=device
    )
    # 创建验证集 DataLoader
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=128,
        shuffle=False,
        collate_fn=tiger_collate_fn,
        num_workers=0
    )
    '''
    train.embedding_dim=128
    train.attn_dim=384
    train.dropout=0.1
    train.num_heads=6
    train.n_layers=8
    train.num_item_embeddings=256
    train.num_user_embeddings=10000
    train.sem_id_dim=3
    train.max_seq_len=20
    '''
    # ========================
    # 3. 模型初始化
    # ========================
    # 根据实际数据调整用户嵌入数量 - 从错误分析来看，可能需要更大的用户ID空间
    # 从注释看应该是13000，但为了安全起见，我们可以设置得更大一些
    model = Tiger(
        embedding_dim=128,
        attn_dim=384,
        dropout=0.1,
        num_heads=6,
        n_layers=8,
        num_item_embeddings=256,   # 对应 RQ-VAE codebook_size
        num_user_embeddings=22363,  # 增加用户嵌入数量以避免索引越界
        sem_id_dim=3               # 对应 RQ-VAE num_codebooks
    ).to(device)

    # ========================
    # 4. 优化器与训练设置
    # ========================
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    num_epochs = 50
    model.train()

    # ========================
    # 5. 训练循环
    # ========================
    for epoch in range(num_epochs):
        total_loss = 0.0
        num_batches = 0

        # 使用 tqdm 包装 dataloader
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
        for batch in progress_bar:
            # 将 batch 中所有张量移到设备
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # 添加调试检查：确保 seq_mask 的值在合理范围内
            # seq_mask 应该是 0/1 的二进制掩码
            if "seq_mask" in batch:
                # 检查 seq_mask 是否包含无效值
                mask_max = batch["seq_mask"].max().item()
                mask_min = batch["seq_mask"].min().item()
                if mask_max > 1.0 or mask_min < 0.0:
                    print(f"Warning: seq_mask contains invalid values! min={mask_min}, max={mask_max}")
                    # 将 seq_mask 限制在 [0, 1] 范围内
                    batch["seq_mask"] = torch.clamp(batch["seq_mask"], 0.0, 1.0)

            optimizer.zero_grad()
            output = model(
                user_input_ids=batch["user_input_ids"],
                item_input_ids=batch["item_input_ids"],
                token_type_ids=batch["token_type_ids"],
                target_input_ids=batch["target_input_ids"],
                target_token_type_ids=batch["target_token_type_ids"],
                seq_mask=batch["seq_mask"]
            )

            loss = output.loss
            if loss is not None:
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                num_batches += 1

                # 更新 tqdm 进度条显示 loss
                progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})

        if num_batches > 0:
            avg_loss = total_loss / num_batches
            print(f"Epoch [{epoch+1}/{num_epochs}] | Avg Loss: {avg_loss:.4f}")
        else:
            print(f"Epoch [{epoch+1}/{num_epochs}] | No valid batches.")

        # ========================
        # 6. 每个 epoch 后评估
        # ========================
        #recall_5, ndcg_5 = evaluate(model, val_dataloader, device, k=5)
        recall_10, ndcg_10 = evaluate(model, val_dataloader, device, k=10)
        print(f"Epoch [{epoch+1}/{num_epochs}] | Recall@10: {recall_10:.4f} | NDCG@10: {ndcg_10:.4f}")
        #print(f"Epoch [{epoch+1}/{num_epochs}] | Recall@5: {recall_5:.4f} | NDCG@5: {ndcg_5:.4f} | Recall@10: {recall_10:.4f} | NDCG@10: {ndcg_10:.4f}")

    # ========================
    # 7. 保存模型
    # ========================
    torch.save(model.state_dict(), "tiger_model_weights.pth")
    print("TIGER 模型权重已保存至 tiger_model_weights.pth")

if __name__ == "__main__":
    main()