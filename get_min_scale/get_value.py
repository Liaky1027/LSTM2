import os
import numpy as np
import pandas as pd
from tqdm import tqdm

# ========== 参数设置 ==========
CSV_DIR = '../data/pkl/'  # 存放多个CSV的文件夹
INPUT_COLUMNS_PATH = '../data/dataset/input_columns.csv'
OUTPUT_COLUMNS_PATH = '../data/dataset/output_columns.csv'
SAVE_DIR = '../data/dataset/'  # 保存 min 和 scale 的位置

# ========== 读取列名 ==========
def read_columns(path):
    with open(path, 'r') as f:
        return f.readline().strip().split()

input_columns = read_columns(INPUT_COLUMNS_PATH)
output_columns = read_columns(OUTPUT_COLUMNS_PATH)

# ========== 初始化最值 ==========
input_min = None
input_max = None
output_min = None
output_max = None

# ========== 获取CSV文件列表 ==========
csv_files = sorted([f for f in os.listdir(CSV_DIR) if f.endswith('.csv')])

print(f"共检测到 {len(csv_files)} 个 CSV 文件")
print("开始逐文件处理并计算 min / max...")

# ========== 逐文件处理 ==========
for file in tqdm(csv_files, desc="Processing CSVs"):
    path = os.path.join(CSV_DIR, file)
    df = pd.read_csv(path)

    # 检查是否缺列
    missing_input = [col for col in input_columns if col not in df.columns]
    missing_output = [col for col in output_columns if col not in df.columns]

    if missing_input or missing_output:
        print(f"⚠️ 文件 {file} 缺失列：", end='')
        if missing_input:
            print(f"input 缺失 {missing_input} ", end='')
        if missing_output:
            print(f"output 缺失 {missing_output}", end='')
        print("\n跳过此文件。\n")
        continue  # 跳过当前文件

    df_input = df[input_columns]
    df_output = df[output_columns]

    input_vals = df_input.values
    output_vals = df_output.values

    # 初始化或更新
    if input_min is None:
        input_min = input_vals.min(axis=0)
        input_max = input_vals.max(axis=0)
        output_min = output_vals.min(axis=0)
        output_max = output_vals.max(axis=0)
    else:
        input_min = np.minimum(input_min, input_vals.min(axis=0))
        input_max = np.maximum(input_max, input_vals.max(axis=0))
        output_min = np.minimum(output_min, output_vals.min(axis=0))
        output_max = np.maximum(output_max, output_vals.max(axis=0))

# ========== 计算 scale ==========
input_scale = input_max - input_min + 1e-8
output_scale = output_max - output_min + 1e-8

# ========== 保存为 CSV ==========
os.makedirs(SAVE_DIR, exist_ok=True)

input_df = pd.DataFrame({
    'column': input_columns,
    'min': input_min,
    'scale': input_scale
})
input_df.to_csv(os.path.join(SAVE_DIR, 'input_norm.csv'), index=False)

output_df = pd.DataFrame({
    'column': output_columns,
    'min': output_min,
    'scale': output_scale
})
output_df.to_csv(os.path.join(SAVE_DIR, 'output_norm.csv'), index=False)

print("✅ 完成：input_norm.csv 和 output_norm.csv 已保存！")
