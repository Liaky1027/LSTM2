import torch
from torch.utils.data import Dataset
import pandas as pd
import os

class TuFangDatasetFromCsv(Dataset):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.seq_len = args.seq_len

        # 读取归一化参数（格式和pkl版本一样）
        input_norm_path = os.path.join(args.norm_dir, 'input_norm.csv')
        output_norm_path = os.path.join(args.norm_dir, 'output_norm.csv')

        self.input_norm = self._read_norm_file(input_norm_path)
        self.output_norm = self._read_norm_file(output_norm_path)

        # 读取输入和输出列名
        with open(os.path.join(args.dataset_dir, 'input_columns.csv'), 'r') as f:
            self.input_columns = f.readline().strip().split()
        with open(os.path.join(args.dataset_dir, 'output_columns.csv'), 'r') as f:
            self.output_columns = f.readline().strip().split()

        # 读取csv数据，抽样（如果需要）
        data_path = os.path.join(args.dataset_dir, args.data_csv)
        raw_data = pd.read_csv(data_path)

        # 取出输入和标签数据
        input_data = torch.tensor(raw_data[self.input_columns].values, dtype=torch.float32)
        label_data = torch.tensor(raw_data[self.output_columns].values, dtype=torch.float32)

        # 计算总样本数（按序列长度切片）
        self.len = len(raw_data) - self.seq_len + 1
        if self.len <= 0:
            raise ValueError(f"数据太短，无法按 seq_len={self.seq_len} 构造序列")

        # 构建序列样本
        self.inputs = torch.zeros(self.len, self.seq_len, input_data.shape[1])
        self.labels = torch.zeros(self.len, self.seq_len, label_data.shape[1])

        for i in range(self.len):
            self.inputs[i] = input_data[i:i + self.seq_len]
            self.labels[i] = label_data[i:i + self.seq_len]

        # 归一化
        self.inputs = (self.inputs - self.input_norm['min']) / self.input_norm['scale']
        self.labels = 1000 * (self.labels - self.output_norm['min']) / self.output_norm['scale']

    def _read_norm_file(self, path):
        df = pd.read_csv(path)
        return {
            'min': torch.tensor(df['min'].values, dtype=torch.float32),
            'scale': torch.tensor(df['scale'].values, dtype=torch.float32)
        }

    def __len__(self):
        return self.len

    def __getitem__(self, index):
        return self.inputs[index], self.labels[index]


# 测试代码
if __name__ == "__main__":
    from options import prepare_train_args
    args = prepare_train_args()
    dataset = TuFangDatasetFromCsv(args)
    print(f"数据集样本数量: {len(dataset)}")
    for i in range(3):
        inp, lab = dataset[i]
        print(f"样本 {i}: 输入形状 {inp.shape}, 标签形状 {lab.shape}")
