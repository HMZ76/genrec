"""
Amazon Dataset for SASRec training.
Simple sequence dataset returning item IDs directly (no semantic IDs).
"""
import os

import random
import torch
from torch.utils.data import Dataset
from typing import Dict, List
from tqdm import tqdm

from amazon import DATASET_CONFIGS, parse_gzip_json
from amazon import AmazonItemDataset #AmazonSeqDataset


class AmazonSASRecDataset(Dataset):
    """
    Amazon Sequence Dataset for SASRec.

    Returns raw item ID sequences for next-item prediction.
    Uses leave-one-out evaluation strategy.

    Training: sliding window on seq[:-2]
    Valid: history=seq[:-2], target=seq[-2]
    Test: history=seq[:-1], target=seq[-1]
    """

    def __init__(
        self,
        root: str = "dataset/amazon",
        split: str = "beauty",
        train_test_split: str = "train",
        max_seq_len: int = 50,
        min_seq_len: int = 5,
    ) -> None:
        self.root = root
        self.split = split.lower()
        self.train_test_split = train_test_split
        self.max_seq_len = max_seq_len
        self.min_seq_len = min_seq_len

        self._load_sequences()
        self._generate_samples()

    def _load_sequences(self) -> None:
        """Load user interaction sequences from reviews."""
        config = DATASET_CONFIGS[self.split]
        reviews_path = os.path.join(self.root, "raw", self.split, config["reviews"])

        user_sequences: Dict[str, List[tuple]] = {}
        self.item_id_mapping: Dict[str, int] = {}

        print(f"Loading sequences from {reviews_path}...")
        for review in tqdm(parse_gzip_json(reviews_path), desc="Processing reviews"):
            asin = review.get('asin')
            user_id = review.get('reviewerID')
            timestamp = review.get('unixReviewTime', 0)

            if asin and user_id:
                if asin not in self.item_id_mapping:
                    # Item IDs start from 1 (0 is padding)
                    self.item_id_mapping[asin] = len(self.item_id_mapping) + 1

                item_id = self.item_id_mapping[asin]
                if user_id not in user_sequences:
                    user_sequences[user_id] = []
                user_sequences[user_id].append((timestamp, item_id))

        # Sort by timestamp and filter short sequences
        self.sequences = []
        for uid, seq in user_sequences.items():
            seq.sort(key=lambda x: x[0])
            items = [x[1] for x in seq]
            if len(items) >= self.min_seq_len:
                self.sequences.append(items)

        self.num_items = len(self.item_id_mapping)
        print(f"Loaded {len(self.sequences)} sequences, {self.num_items} items")

    def _generate_samples(self) -> None:
        """Generate training/evaluation samples."""
        self.samples = []

        if self.train_test_split == "train":
            for full_seq in tqdm(self.sequences, desc="Generating train samples"):
                seq = full_seq[:-2]  # Leave last 2 for valid/test
                if len(seq) < 2:
                    continue
                # One sample per user: full training sequence with multi-position supervision
                history = seq[:-1]
                target = seq[-1]
                self.samples.append({'history': history, 'target': target})

        elif self.train_test_split == "valid":
            print("valid!")
            for full_seq in self.sequences:
                seq = full_seq[:-1]  # Exclude test target
                if len(seq) < 2:
                    continue
                history = seq[max(0, len(seq) - 1 - self.max_seq_len):-1]
                target = seq[-1]
                self.samples.append({'history': history, 'target': target})

        else:  # test
            for full_seq in self.sequences:
                if len(full_seq) < 2:
                    continue
                history = full_seq[max(0, len(full_seq) - 1 - self.max_seq_len):-1]
                target = full_seq[-1]
                self.samples.append({'history': history, 'target': target})

        print(f"Generated {len(self.samples)} {self.train_test_split} samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        sample = self.samples[idx]
        return {
            'history': sample['history'],
            'target': sample['target'],
        }

class AmazonGRDataset(Dataset):
    """
    Amazon Sequence Dataset for SASRec.

    Returns raw item ID sequences for next-item prediction.
    Uses leave-one-out evaluation strategy.

    Training: sliding window on seq[:-2]
    Valid: history=seq[:-2], target=seq[-2]
    Test: history=seq[:-1], target=seq[-1]
    """

    def __init__(
        self,
        root: str = "dataset/amazon",
        split: str = "beauty",
        train_test_split: str = "train",
        max_seq_len: int = 50,
        min_seq_len: int = 5,
    ) -> None:
        self.root = root
        self.split = split.lower()
        self.train_test_split = train_test_split
        self.max_seq_len = max_seq_len
        self.min_seq_len = min_seq_len

        self._load_sequences()
        self._generate_samples()

    def _load_sequences(self) -> None:
        """Load user interaction sequences from reviews."""
        config = DATASET_CONFIGS[self.split]
        reviews_path = os.path.join(self.root, "raw", self.split, config["reviews"])

        user_sequences: Dict[str, List[tuple]] = {}
        self.item_id_mapping: Dict[str, int] = {}
        self.user_id_mapping: Dict[str, int] = {}  # [新增] 记录 user_id 映射

        print(f"Loading sequences from {reviews_path}...")
        for review in tqdm(parse_gzip_json(reviews_path), desc="Processing reviews"):
            asin = review.get('asin')
            user_id = review.get('reviewerID')
            timestamp = review.get('unixReviewTime', 0)

            if asin and user_id:
                # 映射 Item ID
                if asin not in self.item_id_mapping:
                    self.item_id_mapping[asin] = len(self.item_id_mapping) + 1
                
                # [新增] 映射 User ID
                if user_id not in self.user_id_mapping:
                    self.user_id_mapping[user_id] = len(self.user_id_mapping) + 1

                item_id = self.item_id_mapping[asin]
                if user_id not in user_sequences:
                    user_sequences[user_id] = []
                user_sequences[user_id].append((timestamp, item_id))

        # Sort by timestamp and filter short sequences
        self.sequences = []
        for raw_uid, seq in user_sequences.items():
            seq.sort(key=lambda x: x[0])
            items = [x[1] for x in seq]
            if len(items) >= self.min_seq_len:
                mapped_uid = self.user_id_mapping[raw_uid]  # [新增] 获取映射后的数字 uid
                self.sequences.append((mapped_uid, items))  # [修改] 同时保存 uid 和 items

        self.num_items = len(self.item_id_mapping)
        self.num_users = len(self.user_id_mapping) # [新增] 记录用户总数
        print(f"Loaded {len(self.sequences)} sequences, {self.num_items} items, {self.num_users} users")

    def _generate_samples(self) -> None:
        """Generate training/evaluation samples."""
        self.samples = []

        if self.train_test_split == "train":
            # Sliding window for training
            for uid, full_seq in self.sequences: # [修改] 解包 uid
                # Exclude last 2 items (for valid and test)
                seq = full_seq[:-2]
                # Generate sliding window samples
                for i in range(1, len(seq)):
                    history_items = seq[:i]
                    target_item = seq[i]
                    self.samples.append({
                        'uid': uid,              # [新增]
                        'history': history_items,
                        'target': target_item,
                    })
                
        elif self.train_test_split == "valid":
            print("valid!")
            for uid, full_seq in self.sequences: # [修改] 解包 uid
                seq = full_seq[:-1]  # Exclude test target
                if len(seq) < 2:
                    continue
                history = seq[max(0, len(seq) - 1 - self.max_seq_len):-1]
                target = seq[-1]
                self.samples.append({
                    'uid': uid,                  # [新增]
                    'history': history, 
                    'target': target
                })

        else:  # test
            for uid, full_seq in self.sequences: # [修改] 解包 uid
                if len(full_seq) < 2:
                    continue
                history = full_seq[max(0, len(full_seq) - 1 - self.max_seq_len):-1]
                target = full_seq[-1]
                self.samples.append({
                    'uid': uid,                  # [新增]
                    'history': history, 
                    'target': target
                })

        print(f"Generated {len(self.samples)} {self.train_test_split} samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        return {
            'uid': sample['uid'],          # [新增]
            'history': sample['history'],
            'target': sample['target'],
        }

class AmazonHSTUDataset(Dataset):
    """
    Amazon Sequence Dataset for HSTU with timestamp support.

    Returns item ID sequences along with their timestamps for temporal bias.
    """

    def __init__(
        self,
        root: str = "dataset/amazon",
        split: str = "beauty",
        train_test_split: str = "train",
        max_seq_len: int = 50,
        min_seq_len: int = 5,
    ) -> None:
        self.root = root
        self.split = split.lower()
        self.train_test_split = train_test_split
        self.max_seq_len = max_seq_len
        self.min_seq_len = min_seq_len

        self._load_sequences()
        self._generate_samples()

    def _load_sequences(self) -> None:
        """Load user interaction sequences with timestamps."""
        config = DATASET_CONFIGS[self.split]
        reviews_path = os.path.join(self.root, "raw", self.split, config["reviews"])

        user_sequences: Dict[str, List[tuple]] = {}
        self.item_id_mapping: Dict[str, int] = {}

        print(f"Loading sequences from {reviews_path}...")
        for review in tqdm(parse_gzip_json(reviews_path), desc="Processing reviews"):
            asin = review.get('asin')
            user_id = review.get('reviewerID')
            timestamp = review.get('unixReviewTime', 0)

            if asin and user_id:
                if asin not in self.item_id_mapping:
                    self.item_id_mapping[asin] = len(self.item_id_mapping) + 1

                item_id = self.item_id_mapping[asin]
                if user_id not in user_sequences:
                    user_sequences[user_id] = []
                user_sequences[user_id].append((timestamp, item_id))

        # Sort by timestamp and filter short sequences
        self.sequences = []  # List of (items, timestamps)
        for uid, seq in user_sequences.items():
            seq.sort(key=lambda x: x[0])
            timestamps = [x[0] for x in seq]
            items = [x[1] for x in seq]
            if len(items) >= self.min_seq_len:
                self.sequences.append((items, timestamps))

        self.num_items = len(self.item_id_mapping)
        print(f"Loaded {len(self.sequences)} sequences, {self.num_items} items")

    def _generate_samples(self) -> None:
        """Generate training/evaluation samples."""
        self.samples = []

        if self.train_test_split == "train":
            for items, timestamps in tqdm(self.sequences, desc="Generating train samples"):
                # Leave last 2 for valid/test
                items = items[:-2]
                timestamps = timestamps[:-2]
                if len(items) < 2:
                    continue
                # One sample per user: full training sequence with multi-position supervision
                history = items[:-1]
                history_ts = timestamps[:-1]
                target = items[-1]
                self.samples.append({
                    'history': history,
                    'timestamps': history_ts,
                    'target': target,
                })

        elif self.train_test_split == "valid":
            for items, timestamps in self.sequences:
                items = items[:-1]
                timestamps = timestamps[:-1]
                if len(items) < 2:
                    continue
                start = max(0, len(items) - 1 - self.max_seq_len)
                history = items[start:-1]
                history_ts = timestamps[start:-1]
                target = items[-1]
                self.samples.append({
                    'history': history,
                    'timestamps': history_ts,
                    'target': target,
                })

        else:  # test
            for items, timestamps in self.sequences:
                if len(items) < 2:
                    continue
                start = max(0, len(items) - 1 - self.max_seq_len)
                history = items[start:-1]
                history_ts = timestamps[start:-1]
                target = items[-1]
                self.samples.append({
                    'history': history,
                    'timestamps': history_ts,
                    'target': target,
                })

        print(f"Generated {len(self.samples)} {self.train_test_split} samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        return self.samples[idx]

class NewDataset(Dataset):
    def __init__(self, root, split, train_test_split, max_seq_len, min_seq_len):
        self.hstu_dataset = AmazonHSTUDataset(root, split, train_test_split, max_seq_len, min_seq_len)
        self.amazon_item_dataset = AmazonItemDataset(root, split, train_test_split)
        self.embeddings = self.amazon_item_dataset.embeddings
        
    def __getitem__(self, idx):
        ans = self.hstu_dataset[idx]
        history_embeddings = self.embeddings[ans['history']]
        target_embeddings = self.embeddings[ans['target']]
        return {
            'history': ans['history'],
            'history_embeddings': history_embeddings,
            'target_embeddings': target_embeddings,
            'timestamps': ans['timestamps'],
            'target': ans['target'],
        }

    def __len__(self):
        return len(self.hstu_dataset)

def hstu_collate_fn(batch: List[Dict], max_seq_len: int = 50):
    """
    Collate function for HSTU training.

    Pads sequences and timestamps, creates input/target tensors.
    """
    histories = [b['history'] for b in batch]
    timestamps_list = [b['timestamps'] for b in batch]
    targets = [b['target'] for b in batch]

    max_len = min(max(len(h) for h in histories), max_seq_len)

    input_ids = []
    target_ids = []
    timestamps = []

    for history, ts, target in zip(histories, timestamps_list, targets):
        if len(history) > max_len:
            history = history[-max_len:]
            ts = ts[-max_len:]

        seq = history + [target]
        ts_seq = ts + [ts[-1] if ts else 0]  # Use last timestamp for target

        pad_len = max_len + 1 - len(seq)
        padded_seq = [0] * pad_len + seq
        padded_ts = [0] * pad_len + ts_seq

        input_ids.append(padded_seq[:-1])
        target_ids.append(padded_seq[1:])
        timestamps.append(padded_ts[:-1])

    return {
        'input_ids': torch.tensor(input_ids, dtype=torch.long),
        'targets': torch.tensor(target_ids, dtype=torch.long),
        'timestamps': torch.tensor(timestamps, dtype=torch.long),
    }


def hstu_eval_collate_fn(batch: List[Dict], max_seq_len: int = 50):
    """Collate function for HSTU evaluation."""
    histories = [b['history'] for b in batch]
    timestamps_list = [b['timestamps'] for b in batch]
    targets = [b['target'] for b in batch]

    max_len = min(max(len(h) for h in histories), max_seq_len)

    input_ids = []
    timestamps = []

    for history, ts in zip(histories, timestamps_list):
        if len(history) > max_len:
            history = history[-max_len:]
            ts = ts[-max_len:]

        pad_len = max_len - len(history)
        input_ids.append([0] * pad_len + history)
        timestamps.append([0] * pad_len + ts)

    return {
        'input_ids': torch.tensor(input_ids, dtype=torch.long),
        'targets': torch.tensor(targets, dtype=torch.long),
        'timestamps': torch.tensor(timestamps, dtype=torch.long),
    }


def sasrec_collate_fn(batch: List[Dict], max_seq_len: int = 50, num_items: int = 0):
    """
    Collate function for SASRec.

    Pads sequences to same length and creates input/target tensors.
    For training: input = [i1, i2, ..., in], target = [i2, i3, ..., in+1]

    When num_items > 0, also samples one random negative per position (for BCE loss).
    """
    histories = [b['history'] for b in batch]
    targets = [b['target'] for b in batch]

    # Pad to max length in batch
    max_len = min(max(len(h) for h in histories), max_seq_len)

    input_ids = []
    target_ids = []

    for history, target in zip(histories, targets):
        # Truncate if needed
        if len(history) > max_len:
            history = history[-max_len:]

        # Create input and target sequences
        # Input: history padded to max_len
        # Target: history[1:] + [target] padded to max_len
        seq = history + [target]  # Full sequence including target

        # Pad from left (SASRec style)
        pad_len = max_len + 1 - len(seq)
        padded_seq = [0] * pad_len + seq

        input_ids.append(padded_seq[:-1])  # [pad, i1, i2, ..., in]
        target_ids.append(padded_seq[1:])   # [i1, i2, ..., in, target]

    result = {
        'input_ids': torch.tensor(input_ids, dtype=torch.long),
        'targets': torch.tensor(target_ids, dtype=torch.long),
    }

    # Sample negatives for BCE loss: one random item per position, avoiding the positive target
    if num_items > 0:
        neg_ids = []
        for tgt_seq in target_ids:
            neg_seq = []
            for t in tgt_seq:
                if t == 0:  # padding position
                    neg_seq.append(0)
                else:
                    neg = random.randint(1, num_items)
                    while neg == t:
                        neg = random.randint(1, num_items)
                    neg_seq.append(neg)
            neg_ids.append(neg_seq)
        result['negatives'] = torch.tensor(neg_ids, dtype=torch.long)

    return result


def sasrec_eval_collate_fn(batch: List[Dict], max_seq_len: int = 50):
    """Collate function for SASRec evaluation."""
    histories = [b['history'] for b in batch]
    targets = [b['target'] for b in batch]

    max_len = min(max(len(h) for h in histories), max_seq_len)

    input_ids = []
    for history in histories:
        if len(history) > max_len:
            history = history[-max_len:]
        pad_len = max_len - len(history)
        input_ids.append([0] * pad_len + history)

    return {
        'input_ids': torch.tensor(input_ids, dtype=torch.long),
        'targets': torch.tensor(targets, dtype=torch.long),
    }





if __name__ == "__main__":

    dataset = NewDataset(root="./genrec/dataset/amazon", split="beauty", train_test_split="train", max_seq_len=50, min_seq_len=5)
    print(f"Dataset size: {len(dataset)}")
    for i in range(len(dataset)):
        a = dataset[i]

    '''
    dataset = AmazonItemDataset(root="../genrec/dataset/amazon", split="beauty", train_test_split="train")
    print(f"Dataset size: {len(dataset)}")
    print(dataset[0].size())

    dataset = AmazonHSTUDataset(root="../genrec/dataset/amazon", split="beauty", train_test_split="train")
    print(f"Dataset size: {len(dataset)}")
    print(dataset[32])
    '''