import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import logging
from hstu import HSTU
from dataset import AmazonHSTUDataset, hstu_collate_fn, hstu_eval_collate_fn


def setup_logger(log_file):
    """Setup logger for training."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger()


def compute_metrics(logits, targets, k=10):
    """
    Compute Recall@K and NDCG@K.
    """
    # Handle 3D logits from HSTU output (B, L, V)
    if logits.dim() == 3:
        logits = logits[:, -1, :]  # (B, V) - prediction for last item
    
    batch_size = logits.size(0)
    
    # If targets is (batch_size, seq_len), take last item as ground truth
    if targets.dim() > 1:
        targets = targets  # For HSTU eval, targets is already (B,)
    
    # Get top-k predictions
    _, topk_indices = torch.topk(logits, k, dim=-1)  # (batch_size, k)
    
    # Convert targets to (batch_size, 1) for broadcasting
    target_tensor = targets.unsqueeze(1)  # (batch_size, 1)
    
    # Check if target is in top-k
    hit_matrix = (topk_indices == target_tensor).float()  # (batch_size, k)
    
    # Recall@K
    recall_at_k = hit_matrix.any(dim=1).float().mean().item()
    
    # NDCG@K
    discounts = 1.0 / torch.log2(torch.arange(2, k+2).float())  # (k,)
    dcg = (hit_matrix * discounts.to(hit_matrix.device)).sum(dim=1)  # (batch_size,)
    idcg = discounts[0]  # ideal DCG for single relevant item
    ndcg_at_k = (dcg / idcg).mean().item()
    
    return recall_at_k, ndcg_at_k


def evaluate(model, dataloader, device, num_items, k_list=None):
    """Evaluate model on validation/test set with ranking metrics for multiple K values."""
    if k_list is None:
        k_list = [10]
    
    model.eval()
    total_metrics = {k: {'recall': 0.0, 'ndcg': 0.0} for k in k_list}
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            targets = batch['targets'].to(device)
            timestamps = batch['timestamps'].to(device)
            
            logits, _ = model(input_ids, timestamps)
            
            if logits is not None:
                for k in k_list:
                    recall, ndcg = compute_metrics(logits, targets, k=k)
                    total_metrics[k]['recall'] += recall
                    total_metrics[k]['ndcg'] += ndcg
                num_batches += 1
    
    avg_loss = float('inf')  # Evaluation phase doesn't compute loss
    avg_metrics = {}
    for k in k_list:
        avg_metrics[k] = {
            'recall': total_metrics[k]['recall'] / num_batches if num_batches > 0 else 0.0,
            'ndcg': total_metrics[k]['ndcg'] / num_batches if num_batches > 0 else 0.0
        }
    
    return avg_loss, avg_metrics


def train_epoch(model, dataloader, optimizer, scheduler, device, use_sampled_softmax=False):
    """Train model for one epoch."""
    model.train()
    total_loss = 0
    num_samples = 0
    
    for batch in tqdm(dataloader, desc="Training"):
        optimizer.zero_grad()
        
        input_ids = batch['input_ids'].to(device)
        targets = batch['targets'].to(device)
        timestamps = batch['timestamps'].to(device)
        
        if use_sampled_softmax:
            _, loss = model.forward_sampled_softmax(input_ids, timestamps, targets)
        else:
            _, loss = model(input_ids, timestamps, targets)
        
        if loss is not None:
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            
            total_loss += loss.item() * input_ids.size(0)
            num_samples += input_ids.size(0)
    
    avg_loss = total_loss / num_samples if num_samples > 0 else float('inf')
    return avg_loss


def main():
    parser = argparse.ArgumentParser(description='Train HSTU model')
    parser.add_argument('--dataset', type=str, default='beauty', help='Dataset name')
    parser.add_argument('--root', type=str, default='../genrec/dataset/amazon', help='Dataset root path')
    parser.add_argument('--use_sampled_softmax', action='store_true', help='Use sampled softmax loss')
    parser.add_argument('--embed_dim', type=int, default=64, help='Embedding dimension')
    parser.add_argument('--num_heads', type=int, default=2, help='Number of attention heads')
    parser.add_argument('--num_blocks', type=int, default=2, help='Number of HSTU blocks')
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout rate')
    parser.add_argument('--max_seq_len', type=int, default=50, help='Maximum sequence length')
    parser.add_argument('--num_position_buckets', type=int, default=32, help='Number of position buckets')
    parser.add_argument('--num_time_buckets', type=int, default=64, help='Number of time buckets')
    parser.add_argument('--max_position_distance', type=int, default=128, help='Max position distance')
    parser.add_argument('--use_temporal_bias', action='store_true', help='Use temporal attention bias')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='Weight decay')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='Checkpoint directory')
    parser.add_argument('--eval_k', type=int, default=10, help='K for Recall@K and NDCG@K')
    args = parser.parse_args()
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    logger = setup_logger(os.path.join(args.checkpoint_dir, 'train_hstu.log'))
    logger.info(f"Training arguments: {args}")
    
    logger.info("Loading datasets...")
    train_dataset = AmazonHSTUDataset(root=args.root, split=args.dataset, train_test_split="train", max_seq_len=args.max_seq_len)
    valid_dataset = AmazonHSTUDataset(root=args.root, split=args.dataset, train_test_split="valid", max_seq_len=args.max_seq_len)
    test_dataset = AmazonHSTUDataset(root=args.root, split=args.dataset, train_test_split="test", max_seq_len=args.max_seq_len)
    
    num_items = train_dataset.num_items
    logger.info(f"Number of items: {num_items}")
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Valid samples: {len(valid_dataset)}")
    logger.info(f"Test samples: {len(test_dataset)}")
    
    collate_train = lambda x: hstu_collate_fn(x, max_seq_len=args.max_seq_len)
    collate_eval = lambda x: hstu_eval_collate_fn(x, max_seq_len=args.max_seq_len)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_train, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_eval, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_eval, num_workers=4, pin_memory=True)
    
    logger.info("Initializing model...")
    model = HSTU(
        num_items=num_items, 
        max_seq_len=args.max_seq_len, 
        embed_dim=args.embed_dim, 
        num_heads=args.num_heads, 
        num_blocks=args.num_blocks, 
        dropout=args.dropout,
        num_position_buckets=args.num_position_buckets,
        num_time_buckets=args.num_time_buckets,
        max_position_distance=args.max_position_distance,
        use_temporal_bias=args.use_temporal_bias,
    ).to(args.device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Use NDCG as the early stopping criterion
    best_valid_ndcg = -float('inf')
    patience_counter = 0
    
    logger.info("Starting training...")
    # Ensure evaluation at both K=5 and original eval_k
    eval_k_list = sorted(set([5, args.eval_k]))
    
    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, None, args.device, use_sampled_softmax=args.use_sampled_softmax)
        valid_loss, valid_metrics = evaluate(model, valid_loader, args.device, num_items, k_list=eval_k_list)
        
        # Get metrics for original eval_k for early stopping
        valid_recall_k = valid_metrics[args.eval_k]['recall']
        valid_ndcg_k = valid_metrics[args.eval_k]['ndcg']
        
        # Build log message
        log_msg = f"Epoch {epoch+1}/{args.epochs} - Train Loss: {train_loss:.4f}"
        for k in eval_k_list:
            log_msg += f", Recall@{k}: {valid_metrics[k]['recall']:.4f}, NDCG@{k}: {valid_metrics[k]['ndcg']:.4f}"
        logger.info(log_msg)
        
        # Use original eval_k's NDCG to determine if model improved
        if valid_ndcg_k > best_valid_ndcg:
            best_valid_ndcg = valid_ndcg_k
            patience_counter = 0
            
            checkpoint_path = os.path.join(args.checkpoint_dir, f'hstu_{args.dataset}_best.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'valid_ndcg': valid_ndcg_k,
                'args': args
            }, checkpoint_path)
            logger.info(f"Saved best model with NDCG@{args.eval_k}: {valid_ndcg_k:.4f} to {checkpoint_path}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info(f"Early stopping triggered after {epoch+1} epochs")
                break
    
    logger.info("Loading best model for testing...")
    checkpoint_path = os.path.join(args.checkpoint_dir, f'hstu_{args.dataset}_best.pth')
    checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_loss, test_metrics = evaluate(model, test_loader, args.device, num_items, k_list=eval_k_list)
    test_msg = "Test Results"
    for k in eval_k_list:
        test_msg += f" - Recall@{k}: {test_metrics[k]['recall']:.4f}, NDCG@{k}: {test_metrics[k]['ndcg']:.4f}"
    logger.info(test_msg)
    logger.info("Training completed!")


if __name__ == "__main__":
    main()