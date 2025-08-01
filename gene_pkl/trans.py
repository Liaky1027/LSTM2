import os
import pandas as pd
import torch
import pickle
from tqdm import tqdm

# 参数设置
CSV_PATH = '../data/dataset/data5.csv'
INPUT_COLUMNS_PATH = '../data/dataset/input_columns.csv'
OUTPUT_COLUMNS_PATH = '../data/dataset/output_columns.csv'
SEQ_LEN = 200  # 滑动窗口长度
SAVE_DIR = '../data/dataset/samples/'  # 保存目录

os.makedirs(SAVE_DIR, exist_ok=True)

# 读取输入输出列名，空格分隔
def read_columns(filepath):
    with open(filepath, 'r') as f:
        line = f.readline()
        columns = line.strip().split()  # 按空格拆分成列表
    return columns

input_columns = read_columns(INPUT_COLUMNS_PATH)
output_columns = read_columns(OUTPUT_COLUMNS_PATH)

print(f"读取到输入列 {len(input_columns)} 个：{input_columns[:5]} ...")
print(f"读取到输出列 {len(output_columns)} 个：{output_columns[:5]} ...")

# 读取CSV数据
data = pd.read_csv(CSV_PATH)
data_len = len(data) - SEQ_LEN + 1

# 转换为tensor
input_tensor = torch.tensor(data[input_columns].values, dtype=torch.float32)
label_tensor = torch.tensor(data[output_columns].values, dtype=torch.float32)

# 构造滑动窗口
input_seqs = torch.zeros(data_len, SEQ_LEN, input_tensor.shape[1])
label_seqs = torch.zeros(data_len, SEQ_LEN, label_tensor.shape[1])

for i in range(data_len):
    input_seqs[i] = input_tensor[i:i + SEQ_LEN]
    label_seqs[i] = label_tensor[i:i + SEQ_LEN]

print(f"构造完成，总样本数: {data_len}")

# 保存每一组样本为 .pkl 文件（无归一化）带进度条，并添加检查
print(f'开始保存 {data_len} 个样本到 {SAVE_DIR}')

for i in tqdm(range(data_len), desc="Saving .pkl files"):
    sample = {
        'input': input_seqs[i].numpy(),   # 转成 numpy ndarray
        'label': label_seqs[i].numpy()
    }

    if i < 5:  # 只打印前5个样本，避免输出过多
        print(f"Sample {i} - input shape: {sample['input'].shape}, dtype: {sample['input'].dtype}")
        print(f"Sample {i} - label shape: {sample['label'].shape}, dtype: {sample['label'].dtype}")

    sample_path = os.path.join(SAVE_DIR, f'sample_{i:05d}.pkl')
    with open(sample_path, 'wb') as f:
        pickle.dump(sample, f)

    if i < 5:
        size_kb = os.path.getsize(sample_path) / 1024
        print(f"Sample {i} saved, file size: {size_kb:.2f} KB")

print('保存完成 ✅')
