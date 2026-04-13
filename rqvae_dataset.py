from torch.utils.data import DataLoader, Dataset
from amazon import AmazonItemDataset
from rqvae import RQVAE
import torch
from dataset import AmazonSASRecDataset, AmazonGRDataset

class TigerDataset(Dataset):
    def __init__(self, root, rqvae_path, train_test_split='train', device='cuda'):
        super().__init__()
        self.item_dataset = AmazonItemDataset(root="../genrec/dataset/amazon", split="beauty", train_test_split="all")
        self.sasrec_dataset = AmazonGRDataset(root="../genrec/dataset/amazon", split="beauty", train_test_split=train_test_split, max_seq_len=20)
        self.item_embeddings = self.item_dataset.embeddings
        print("\n正在加载模型权重...")
        hidden_dims_list = [512, 256, 128, 64, 32] 
        self.rqvae = RQVAE(
            input_dim=768, 
            hidden_dims=hidden_dims_list, 
            num_codebooks=3, 
            codebook_size=256
        ).to(device)
        #RQVAE(input_dim=768, hidden_dims=[512,256,128,64,32], num_codebooks=3, codebook_size=256).to(device)
        self.rqvae.load_state_dict(torch.load("rqvae_best_model.pth", map_location=device))
        self.rqvae.eval()
        print("模型权重加载完成！")
        self.device = device
    def __len__(self):
        return len(self.sasrec_dataset)
    
    def __getitem__(self, idx):
        ans = self.sasrec_dataset[idx]
        
        ans["history"] = [i-1 for i in ans["history"]]
        ans['target'] -= 1
        his_emb = torch.from_numpy(self.item_embeddings[ans["history"]]).float()
        his_emb = his_emb.to(self.device)
        target_emb = torch.from_numpy(self.item_embeddings[ans["target"]]).float() 
        target_emb = target_emb.to(self.device).unsqueeze(0)
        with torch.no_grad():
            z = self.rqvae.encoder(his_emb)
            _, his_sem_ids = self.rqvae.rq(z)
            z = self.rqvae.encoder(target_emb)
            _, target_sem_ids = self.rqvae.rq(z)
        all_indices = []
        all_indices.append(torch.stack(his_sem_ids, dim=1).cpu())
        history_semantic_ids = torch.cat(all_indices, dim=0).numpy()
        all_indices = []
        all_indices.append(torch.stack(target_sem_ids, dim=1).cpu())
        target_semantic_ids = torch.cat(all_indices, dim=0).numpy()
        return {
            'user_id': ans["uid"],
            "history_semantic_ids": history_semantic_ids,
            "target_semantic_ids": target_semantic_ids[0]
        }

def tiger_collate_fn(batch):
    """
    将 TigerDataset 输出的单个样本打包成 Batch Tensor，并处理变长序列的 Padding。
    输入格式: {"history_semantic_ids": (L, 3), "target_semantic_ids": (3,)}
    """
    B = len(batch)
    sem_id_dim = 3  # RQ-VAE 生成的 codebook 数量
    
    # 找出当前 batch 中最长的历史序列长度 (注意这里是 item 的数量)
    max_item_len = max(len(x["history_semantic_ids"]) for x in batch)
    max_seq_len = max_item_len * sem_id_dim  # 展平后的真实 Token 长度
    
    # 初始化空的 Tensor (默认填充 pad_id = 0)
    item_input_ids = torch.zeros((B, max_seq_len), dtype=torch.long)
    token_type_ids = torch.zeros((B, max_seq_len), dtype=torch.long)
    seq_mask = torch.zeros((B, max_seq_len), dtype=torch.long)
    
    target_input_ids = torch.zeros((B, sem_id_dim), dtype=torch.long)
    # target_token_type 永远是固定的 [0, 1, 2]
    target_token_type_ids = torch.arange(sem_id_dim).unsqueeze(0).expand(B, -1).long()
    
    # 如果你的数据集没有 User ID，我们可以传入一个统一的 dummy ID (例如 0)
    user_input_ids = torch.tensor([[x["user_id"]] for x in batch])

    for i, sample in enumerate(batch):
        # 1. 将 (L, 3) 的二维数组展平成 (L*3,) 的一维序列
        his_flat = torch.from_numpy(sample["history_semantic_ids"]).view(-1)
        tgt_flat = torch.from_numpy(sample["target_semantic_ids"]).view(-1)
        
        L = len(his_flat)
        
        # 2. 采用【左侧填充】(Left Padding)，这对于生成式自回归模型更友好
        # 将真实序列放在最右边，左边留下的就是 0
        item_input_ids[i, max_seq_len - L:] = his_flat
        
        # 生成 token type: 0, 1, 2, 0, 1, 2 ...
        token_type_ids[i, max_seq_len - L:] = torch.arange(L) % sem_id_dim
        
        # 生成 mask: 真实数据处为 1，填充处为 0
        seq_mask[i, max_seq_len - L:] = 1
        
        # 目标直接赋值
        target_input_ids[i] = tgt_flat

    # 返回的字典 key 必须和 Tiger 模型的 forward 参数名严格对应
    return {
        "user_input_ids": user_input_ids,
        "item_input_ids": item_input_ids,
        "token_type_ids": token_type_ids,
        "target_input_ids": target_input_ids,
        "target_token_type_ids": target_token_type_ids,
        "seq_mask": seq_mask
    }        


if __name__ == "__main__":
    dataset = TigerDataset("../genrec/dataset/amazon", "rqvae_model_weights.pth", torch.device("cuda"))
    dataLoader = DataLoader(dataset, batch_size=32, collate_fn=tiger_collate_fn)
    for batch in dataLoader:
        print(batch)
        break