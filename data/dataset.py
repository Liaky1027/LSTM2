import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from options import prepare_train_args


class TuFangDataset(Dataset):
    def __init__(self, args, is_train=None):
        super().__init__()
        self.args = args
        self.seq_len = self.args.seq_len
        data2, input2, label2 = self.loading('data/dataset/data4.csv')
        # data2, input2, label2 = self.loading('dataset/data4.csv')
        self.label = label2
        self.input = input2

        # -------- label归一化 --------
        label_min = self.label.min(dim=0, keepdim=True)[0][0, 0, :]
        label_max = self.label.max(dim=0, keepdim=True)[0][0, 0, :]
        self.label_min = label_min
        self.label_scale = label_max - label_min + 1e-8
        self.label = 1000 * (self.label - label_min) / self.label_scale

        # -------- input归一化 --------
        input_min = self.input.min(dim=0, keepdim=True)[0][0, 0, :]
        input_max = self.input.max(dim=0, keepdim=True)[0][0, 0, :]
        self.input_min = input_min
        self.input_scale = input_max - input_min + 1e-8
        self.input = (self.input - input_min) / self.input_scale

        # -------- 划分训练集/测试集 --------
        np.random.seed(seed=10)
        indices = np.arange(self.len)
        train_indices = indices[:3 * self.len // 4]
        test_indices = indices[3 * self.len // 4:]
        train_indices = torch.tensor(train_indices, dtype=torch.int64)
        test_indices = torch.tensor(test_indices, dtype=torch.int64)

        if is_train:
            self.input = self.input[train_indices]
            self.label = self.label[train_indices]
        else:
            self.input = self.input[test_indices]
            self.label = self.label[test_indices]

    def loading(self, filename):
        data = pd.read_csv(filename).iloc[::5]
        self.len = len(data) - self.seq_len + 1

        with open('data/dataset/input_columns.csv', 'r') as file:
            input_columns = file.readline().strip().split()
            self.input_columns = input_columns
        with open('data/dataset/output_columns.csv', 'r') as file:
            output_columns = file.readline().strip().split()
            self.output_columns = output_columns

        press_input = data[input_columns]
        press_label = data[output_columns]
        press_input = torch.tensor(press_input.values.astype(float), dtype=torch.float32)
        press_label = torch.tensor(press_label.values.astype(float), dtype=torch.float32)

        input = torch.zeros(self.len, self.seq_len, press_input.shape[1])
        label = torch.zeros(self.len, self.seq_len, press_label.shape[1])
        for i in range(self.len):
            input[i] = press_input[i:i + self.seq_len]
            label[i] = press_label[i:i + self.seq_len]

        return data, input, label

    def __getitem__(self, index):
        return self.input[index], self.label[index]

    def __len__(self):
        return len(self.input)


if __name__ == '__main__':
    args = prepare_train_args()
    dataset = TuFangDataset(args)
    inp, lab = dataset[5]
    print(inp.shape, lab.shape)
    print(len(dataset))
