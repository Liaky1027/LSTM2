import os
import torch
from torch.utils.data import Dataset
import pickle
import pandas as pd
import random
from options import prepare_train_args

class TuFangDatasetFromPkl(Dataset):
    def __init__(self, args, is_train=True):  # is_train 直接作为参数传入
        super().__init__()
        self.args = args
        self.is_train = is_train

        # 根据is_train选择路径
        if self.is_train:
            self.pkl_dir = args.train_pkl_dir
        else:
            self.pkl_dir = args.val_pkl_dir

        # 读取归一化参数
        input_norm_path = os.path.join(args.norm_dir, 'input_norm.csv')
        output_norm_path = os.path.join(args.norm_dir, 'output_norm.csv')

        self.input_norm = self._read_norm_file(input_norm_path)
        self.output_norm = self._read_norm_file(output_norm_path)

        # 获取所有pkl文件
        self.pkl_files = [os.path.join(self.pkl_dir, f) for f in os.listdir(self.pkl_dir) if f.endswith('.pkl')]
        if not self.pkl_files:
            raise ValueError(f"No .pkl files found in directory: {self.pkl_dir}")
        self.len = len(self.pkl_files)

    def _read_norm_file(self, path):
        df = pd.read_csv(path)
        return {
            'min': torch.tensor(df['min'].values, dtype=torch.float32),
            'scale': torch.tensor(df['scale'].values, dtype=torch.float32)
        }

    def __len__(self):
        return self.len

    def __getitem__(self, index):
        pkl_path = random.choice(self.pkl_files)
        with open(pkl_path, 'rb') as f:
            sample = pickle.load(f)

        input_tensor = torch.tensor(sample['input'], dtype=torch.float32)
        label_tensor = torch.tensor(sample['label'], dtype=torch.float32)

        input_tensor = (input_tensor - self.input_norm['min']) / self.input_norm['scale']
        label_tensor = 1000 * (label_tensor - self.output_norm['min']) / self.output_norm['scale']

        return input_tensor, label_tensor


# 测试
if __name__ == "__main__":
    args = prepare_train_args()

    train_dataset = TuFangDatasetFromPkl(args, is_train=True)
    print(f"训练集样本数量: {len(train_dataset)}")
    for i in range(3):
        inp, lab = train_dataset[i]
        print(f"训练样本{i}: 输入形状 {inp.shape}, 标签形状 {lab.shape}")

    val_dataset = TuFangDatasetFromPkl(args, is_train=False)
    print(f"验证集样本数量: {len(val_dataset)}")
    for i in range(3):
        inp, lab = val_dataset[i]
        print(f"验证样本{i}: 输入形状 {inp.shape}, 标签形状 {lab.shape}")