import pandas as pd
import os

def extract_train_data_from_csv(input_path, output_path, step=5, num_samples=1500):
    """
    从原始CSV文件中每隔step行读取一次，并取前num_samples条作为训练集
    :param input_path: 原始CSV文件路径
    :param output_path: 输出CSV文件路径
    :param step: 每隔几行读取一行
    :param num_samples: 要提取的训练样本数量
    """
    print(f"正在从 {input_path} 中读取数据...")
    df = pd.read_csv(input_path)

    # 每隔 step 行读取一次
    sampled_df = df.iloc[::step].reset_index(drop=True)

    # 取前 num_samples 条作为训练集
    train_data = sampled_df.head(num_samples)

    # 保存为新的 CSV 文件
    train_data.to_csv(output_path, index=False)
    print(f"✅ 已成功导出 {num_samples} 条训练数据到 {output_path}")

if __name__ == '__main__':
    input_csv = 'data/dataset/data4.csv'        # 原始数据路径
    output_csv = 'data/dataset/train_raw.csv'    # 输出路径

    extract_train_data_from_csv(
        input_path=input_csv,
        output_path=output_csv,
        step=5,              # 每隔5行读取
        num_samples=1500     # 取前1500个样本
    )