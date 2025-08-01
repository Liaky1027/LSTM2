import os
import torch
from torch.utils.data import Dataset
import pickle
import pandas as pd
import random
from options import prepare_train_args

class TuFangDatasetFromPkl(Dataset):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.pkl_dir = args.pkl_dir

        # 读取归一化参数
        input_norm_path = os.path.join(args.norm_dir, 'input_norm.csv')
        output_norm_path = os.path.join(args.norm_dir, 'output_norm.csv')

        self.input_norm = self._read_norm_file(input_norm_path)
        self.output_norm = self._read_norm_file(output_norm_path)

        # 获取所有pkl文件列表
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
        # 随机读取一个pkl
        pkl_path = random.choice(self.pkl_files)
        with open(pkl_path, 'rb') as f:
            sample = pickle.load(f)

        # 转 tensor
        input_tensor = torch.tensor(sample['input'], dtype=torch.float32)
        label_tensor = torch.tensor(sample['label'], dtype=torch.float32)

        # -------- input 归一化 --------
        input_tensor = (input_tensor - self.input_norm['min']) / self.input_norm['scale']

        # -------- label 归一化 --------
        label_tensor = 1000 * (label_tensor - self.output_norm['min']) / self.output_norm['scale']

        return input_tensor, label_tensor



# 测试代码
if __name__ == "__main__":
    args = prepare_train_args()
    dataset = TuFangDatasetFromPkl(args)
    print(f"数据集样本数量: {len(dataset)}")
    for i in range(3):
        inp, lab = dataset[i]  # 每次随机读一个pkl
        print(f"样本 {i}: 输入形状 {inp.shape}, 标签形状 {lab.shape}")
