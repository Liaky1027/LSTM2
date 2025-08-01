import os
import torch
from torch.utils.data import Dataset
import pickle
import random
from options import prepare_train_args

class TuFangDatasetFromPkl(Dataset):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.pkl_dir = args.pkl_dir
        # 获取所有pkl文件列表
        self.pkl_files = [os.path.join(args.pkl_dir, f) for f in os.listdir(args.pkl_dir) if f.endswith('.pkl')]
        if not self.pkl_files:
            raise ValueError(f"No .pkl files found in directory: {args.pkl_dir}")
        self.len = len(self.pkl_files)

    def __len__(self):
        return self.len

    def __getitem__(self, index):
        # 如果你想每次随机读取一个pkl，而不是用index对应的文件：
        # 随机选一个pkl文件
        random_pkl_path = random.choice(self.pkl_files)
        with open(random_pkl_path, 'rb') as f:
            sample = pickle.load(f)
        # sample中是 {'input': ndarray, 'label': ndarray}，转成tensor返回
        input_tensor = torch.tensor(sample['input'], dtype=torch.float32)
        label_tensor = torch.tensor(sample['label'], dtype=torch.float32)
        return input_tensor, label_tensor


# 测试代码
if __name__ == "__main__":
    args = prepare_train_args()
    dataset = TuFangDatasetFromPkl(args)
    print(f"数据集样本数量: {len(dataset)}")
    for i in range(3):
        inp, lab = dataset[i]  # 每次随机读一个pkl
        print(f"样本 {i}: 输入形状 {inp.shape}, 标签形状 {lab.shape}")
