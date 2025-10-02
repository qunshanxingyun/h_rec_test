import os
import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split

def preprocess_bsgam_split():
    """
    一个完整的数据处理流程，旨在精确复现BSGAM论文中的数据划分。
    
    流程:
    1. 加载BSGAM的prescript.csv和索引文件。
    2. 使用索引文件分离出与原文一致的测试集。
    3. 将剩余数据按比例划分为训练集和验证集。
    4. 加载ID-Name字典。
    5. 将所有处理好的数据保存到新的.pkl文件中。
    """
    DATA_DIR = './data_BSGAM'
    print(f"--- 开始复现BSGAM的数据划分流程 ---")
    print(f"数据文件根目录: {DATA_DIR}")

    # --- 1. 加载BSGAM的处方数据 (prescript.csv) ---
    try:
        prescript_df = pd.read_csv(os.path.join(DATA_DIR, 'prescript.csv'), encoding='utf-8')
        print(f"成功加载 prescript.csv, 总计 {len(prescript_df)} 条处方。")
    except FileNotFoundError:
        print("错误: 未找到 'prescript.csv'。请确保BSGAM的数据文件已放置在data目录。")
        return

    # --- 2. 加载BSGAM的测试集索引 ---
    try:
        indices_df = pd.read_csv(os.path.join(DATA_DIR, 'dataset_indices.csv'))
        test_indices = indices_df['Test_Indices'].dropna().astype(int).tolist()
        print(f"成功加载测试集索引, 测试集大小: {len(test_indices)}")
    except FileNotFoundError:
        print("错误: 未找到 'dataset_indices.csv'。")
        return

    # --- 3. 分离测试集和剩余数据 ---
    all_indices = list(range(len(prescript_df)))
    
    # 使用集合操作找到不属于测试集的索引
    train_val_indices = sorted(list(set(all_indices) - set(test_indices)))
    
    print(f"已分离出测试集。剩余的训练+验证集大小: {len(train_val_indices)}")
    
    # --- 4. 划分训练集和验证集 ---
    # BSGAM的比例大约是 60:20:20, 意味着在剩余的80%数据中，训练集占75%，验证集占25%。
    # (60 / (60+20) = 0.75)
    train_indices, validation_indices = train_test_split(
        train_val_indices,
        test_size=0.25, # 20% / 80% = 0.25
        random_state=42 # 使用固定的随机种子保证划分的可复现性
    )
    
    print("\n--- 最终划分结果 ---")
    print(f"训练集大小: {len(train_indices)} (期望: ~20259)")
    print(f"验证集大小: {len(validation_indices)} (期望: ~6753)")
    print(f"测试集大小: {len(test_indices)} (期望: 6753)")
    
    # --- 5. 将处方数据转换为结构化列表 ---
    # (此部分逻辑与我们之前的预处理脚本类似)
    all_prescriptions = []
    for i in range(len(prescript_df)):
        symptom_ids_str = prescript_df.iloc[i, 0]
        herb_ids_str = prescript_df.iloc[i, 1]
        
        # eval() 将字符串 '[id1, id2]' 转换为列表 [id1, id2]
        symptom_ids = eval(symptom_ids_str)
        # BSGAM的草药ID是从390开始的，我们需要将其映射回0-810
        herb_ids = [hid - 390 for hid in eval(herb_ids_str)]
        
        all_prescriptions.append({
            'symptoms': symptom_ids,
            'herbs': herb_ids
        })
        
    # 根据索引提取对应的数据
    final_train_data = [all_prescriptions[i] for i in train_indices]
    final_validation_data = [all_prescriptions[i] for i in validation_indices]
    final_test_data = [all_prescriptions[i] for i in test_indices]

    # --- 6. 加载ID-Name字典 ---
    # (使用我们之前的数据集中的字典文件)
    try:
        with open(os.path.join(DATA_DIR, 'herbs_contains.txt'), 'r', encoding='utf-8') as f:
            id_to_herb = [line.strip() for line in f.readlines()]
        herb_to_id = {herb: i for i, herb in enumerate(id_to_herb)}

        with open(os.path.join(DATA_DIR, 'symptom_contains.txt'), 'r', encoding='utf-8') as f:
            id_to_symptom = [line.strip() for line in f.readlines()]
        symptom_to_id = {symptom: i for i, symptom in enumerate(id_to_symptom)}
        print("\n成功加载症状和草药的ID-Name字典。")
    except FileNotFoundError:
        print("警告: 未找到'herbs_contains.txt'或'symptom_contains.txt'。")
        # 创建空的字典以避免程序崩溃
        id_to_herb, herb_to_id, id_to_symptom, symptom_to_id = [], {}, [], {}


    # --- 7. 保存最终处理好的数据 ---
    processed_data_bsgam = {
        'train': final_train_data,
        'validation': final_validation_data,
        'test': final_test_data,
        'id_to_herb': id_to_herb,
        'herb_to_id': herb_to_id,
        'id_to_symptom': id_to_symptom,
        'symptom_to_id': symptom_to_id,
        'num_herbs': len(id_to_herb),
        'num_symptoms': len(id_to_symptom)
    }

    output_path = os.path.join(DATA_DIR, 'processed_data_bsgam_split.pkl')
    with open(output_path, 'wb') as f:
        pickle.dump(processed_data_bsgam, f)
        
    print(f"\n所有数据已成功处理并保存到: {output_path}")

if __name__ == '__main__':
    preprocess_bsgam_split()