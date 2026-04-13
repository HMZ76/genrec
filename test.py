import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import collections

# ==========================================
# 新增: 极简 PyTorch K-Means 聚类函数
# ==========================================
def kmeans_pytorch(x, num_clusters, num_iters=20):
    N, D = x.shape
    # 随机选择 N 个样本中的 num_clusters 个作为初始聚类中心
    indices = torch.randperm(N)[:num_clusters]
    centroids = x[indices].clone()
    
    for _ in range(num_iters):
        # 计算所有点到所有聚类中心的距离 (N, num_clusters)
        dist = torch.cdist(x, centroids)
        # 为每个点分配最近的中心
        labels = dist.argmin(dim=1)
        
        # 更新聚类中心
        for k in range(num_clusters):
            mask = (labels == k)
            if mask.any():
                centroids[k] = x[mask].mean(dim=0)
    return centroids

# ==========================================
# 1. 定义 RQ-VAE 核心组件 (包含 KMeans 初始化)
# ==========================================

class ResidualVectorQuantizer(nn.Module):
    def __init__(self, dim, num_codebooks, codebook_size):
        super().__init__()
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.codebooks = nn.ParameterList([
            nn.Parameter(torch.randn(codebook_size, dim)) for _ in range(num_codebooks)
        ])
        
    def forward(self, z):
        residual = z
        quantized_out = 0
        indices = []
        
        for i in range(self.num_codebooks):
            codebook = self.codebooks[i]
            # 计算距离
            dist = (
                residual.pow(2).sum(1, keepdim=True) 
                - 2 * residual @ codebook.t() 
                + codebook.pow(2).sum(1, keepdim=True).t()
            )
            idx = dist.argmin(dim=-1)
            indices.append(idx)
            
            z_q = F.embedding(idx, codebook)
            residual = residual - z_q
            quantized_out = quantized_out + z_q
            
        quantized_st = z + (quantized_out - z).detach()
        return quantized_st, indices

    @torch.no_grad()
    def init_codebooks_with_kmeans(self, z, num_iters=20):
        """
        使用 K-Means 逐层初始化码本
        """
        print("开始 K-Means 码本初始化...")
        residual = z.clone()
        for i in range(self.num_codebooks):
            print(f"  正在初始化第 {i+1}/{self.num_codebooks} 层码本...")
            # 对当前的残差执行 K-Means
            centroids = kmeans_pytorch(residual, self.codebook_size, num_iters=num_iters)
            # 将聚类中心赋值给码本权重
            self.codebooks[i].data.copy_(centroids)
            
            # 计算这一层量化后的新残差，传递给下一层
            dist = torch.cdist(residual, centroids)
            idx = dist.argmin(dim=-1)
            z_q = F.embedding(idx, centroids)
            residual = residual - z_q
        print("K-Means 码本初始化完成！\n")

class RQVAE(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=512, num_codebooks=3, codebook_size=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.rq = ResidualVectorQuantizer(hidden_dim, num_codebooks, codebook_size)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        z_q, indices = self.rq(z)
        x_recon = self.decoder(z_q)
        return x_recon, z, z_q, indices

# ==========================================
# 2. 评估逻辑定义（此处保留用于验证）
# ==========================================

def get_collision_rate(model, data_tensor, device, codebook_size=256):
    model.eval()
    all_indices = []
    with torch.no_grad():
        batch_size = 1024
        for i in range(0, data_tensor.size(0), batch_size):
            batch_x = data_tensor[i:i+batch_size].to(device)
            z = model.encoder(batch_x)
            _, indices = model.rq(z)
            all_indices.append(torch.stack(indices, dim=1).cpu())
    
    full_indices = torch.cat(all_indices, dim=0).numpy()
    num_items = full_indices.shape[0]
    
    unique_codes = len(set(tuple(row) for row in full_indices))
    collision_rate = (1 - unique_codes / num_items) * 100
    
    layer1_usage = len(np.unique(full_indices[:, 0])) / codebook_size * 100
    
    return collision_rate, layer1_usage

# ==========================================
# 3. 【修改】: 纯推理脚本 - 加载训练好的模型并生成 semantic_id
# ==========================================

if __name__ == "__main__":
    # 模拟数据加载 (根据你的实际情况替换)
    # from dataset import NewDataset
    # dataset = NewDataset(root="../genrec/dataset/amazon", split="beauty", train_test_split="train", max_seq_len=50, min_seq_len=5)
    # array = dataset.amazon_item_dataset.embeddings

    # 使用随机数据模拟 11500x768
    array = np.random.randn(11500, 768).astype(np.float32) 

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_tensor = torch.from_numpy(array).float()

    # 创建模型实例
    model = RQVAE(input_dim=768, hidden_dim=512, num_codebooks=3, codebook_size=256).to(device)

    # 加载已保存的模型权重
    model_path = "rqvae_model_weights.pth"
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"成功加载模型权重: {model_path}")
    except FileNotFoundError:
        print(f"错误: 找不到模型文件 {model_path}。请先运行 rqvae.py 进行训练并保存权重。")
        exit(1)

    model.eval()

    # 生成 semantic_id
    print("\n正在生成 semantic_id...")
    all_indices = []
    with torch.no_grad():
        batch_size = 1024
        for i in range(0, data_tensor.size(0), batch_size):
            batch_x = data_tensor[i:i+batch_size].to(device)
            z = model.encoder(batch_x)
            _, indices = model.rq(z)
            all_indices.append(torch.stack(indices, dim=1).cpu())

    semantic_ids = torch.cat(all_indices, dim=0).numpy()
    print("前5个样本的semantic_id (每行对应一个样本的多层码本索引):")
    for i in range(min(5, len(semantic_ids))):
        print(f"Sample {i}: {semantic_ids[i]}")

    # 可选：保存 semantic_id 到文件
    # np.save("semantic_ids.npy", semantic_ids)
    # print(f"\nsemantic_id 已保存至 semantic_ids.npy (shape: {semantic_ids.shape})")

    # 可选：计算并打印碰撞率（用于验证模型质量）
    c_rate, l1_usage = get_collision_rate(model, data_tensor, device)
    print(f"\n加载模型后的评估指标:")
    print(f"  碰撞率: {c_rate:5.2f}%")
    print(f"  码本1利用率: {l1_usage:5.1f}%")

    # ==========================================
    # 4. 保存模型权重
    # ==========================================
    save_path = "rqvae_best_model.pth"

    # 保存整个模型的参数
    torch.save(model.state_dict(), save_path)
    print(f"模型权重已保存至: {save_path}")

    # ==========================================
    # 附：如何加载模型（在未来的脚本中用到）
    # ==========================================
    """
    # 1. 重新初始化相同结构的模型
    loaded_model = RQVAE(
        input_dim=768, 
        hidden_dims=[256, 128, 32], # 确保和训练时设置的一致
        num_codebooks=3, 
        codebook_size=256
    ).to(device)

    # 2. 加载权重
    loaded_model.load_state_dict(torch.load("rqvae_best_model.pth"))
    loaded_model.eval() # 切换到评估模式
    print("模型加载成功，可以开始提取 Semantic IDs！")
    """