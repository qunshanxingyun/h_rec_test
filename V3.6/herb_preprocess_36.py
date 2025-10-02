"""
V3.6中药性味归经数据预处理
从herb.xlsx提取性味归经信息并编码
"""
import pandas as pd
import pickle
import numpy as np
import os


# 性味归经的标准类别
PROPERTY_CATEGORIES = ['cold', 'cool', 'neutral', 'warm', 'hot']
FLAVOR_CATEGORIES = ['sour', 'bitter', 'sweet', 'pungent', 'salty', 'bland', 'astringent']
CHANNEL_CATEGORIES = ['lung', 'large intestine', 'stomach', 'spleen', 'heart', 
                     'small intestine', 'bladder', 'kidney', 'pericardium', 
                     'triple energizer', 'gallbladder', 'liver']

# 中文到英文的映射（如果数据是中文）
PROPERTY_MAP = {
    '寒': 'cold', 'cold': 'cold', '大寒': 'cold',
    '凉': 'cool', 'cool': 'cool', '微寒': 'cool',
    '平': 'neutral', 'neutral': 'neutral',
    '温': 'warm', 'warm': 'warm', '微温': 'warm',
    '热': 'hot', 'hot': 'hot', '大热': 'hot'
}

FLAVOR_MAP = {
    '酸': 'sour', 'sour': 'sour',
    '苦': 'bitter', 'bitter': 'bitter',
    '甘': 'sweet', 'sweet': 'sweet',
    '辛': 'pungent', 'pungent': 'pungent',
    '咸': 'salty', 'salty': 'salty',
    '淡': 'bland', 'bland': 'bland',
    '涩': 'astringent', 'astringent': 'astringent'
}

CHANNEL_MAP = {
    '肺': 'lung', 'lung': 'lung',
    '大肠': 'large intestine', 'large intestine': 'large intestine',
    '胃': 'stomach', 'stomach': 'stomach',
    '脾': 'spleen', 'spleen': 'spleen',
    '心': 'heart', 'heart': 'heart',
    '小肠': 'small intestine', 'small intestine': 'small intestine',
    '膀胱': 'bladder', 'bladder': 'bladder',
    '肾': 'kidney', 'kidney': 'kidney',
    '心包': 'pericardium', 'pericardium': 'pericardium',
    '三焦': 'triple energizer', 'triple energizer': 'triple energizer',
    '胆': 'gallbladder', 'gallbladder': 'gallbladder',
    '肝': 'liver', 'liver': 'liver'
}


def normalize_property(property_str):
    """标准化性味"""
    if pd.isna(property_str):
        return None
    
    property_str = str(property_str).strip().lower()
    
    # 尝试映射
    for key, value in PROPERTY_MAP.items():
        if key in property_str:
            return value
    
    return None


def normalize_flavors(flavor_str):
    """标准化味，返回列表（可能多个）"""
    if pd.isna(flavor_str):
        return []
    
    flavor_str = str(flavor_str).strip().lower()
    flavors = []
    
    # 检查每个已知的味
    for key, value in FLAVOR_MAP.items():
        if key in flavor_str:
            if value not in flavors:
                flavors.append(value)
    
    return flavors


def normalize_channels(channel_str):
    """标准化归经，返回列表（可能多个）"""
    if pd.isna(channel_str):
        return []
    
    channel_str = str(channel_str).strip().lower()
    channels = []
    
    # 处理逗号分隔
    parts = channel_str.replace('，', ',').split(',')
    
    for part in parts:
        part = part.strip()
        for key, value in CHANNEL_MAP.items():
            if key in part:
                if value not in channels:
                    channels.append(value)
                break
    
    return channels


def encode_property(property_value):
    """将性编码为one-hot向量"""
    vector = [0] * len(PROPERTY_CATEGORIES)
    if property_value in PROPERTY_CATEGORIES:
        idx = PROPERTY_CATEGORIES.index(property_value)
        vector[idx] = 1
    return vector


def encode_flavors(flavor_list):
    """将味编码为multi-hot向量"""
    vector = [0] * len(FLAVOR_CATEGORIES)
    for flavor in flavor_list:
        if flavor in FLAVOR_CATEGORIES:
            idx = FLAVOR_CATEGORIES.index(flavor)
            vector[idx] = 1
    return vector


def encode_channels(channel_list):
    """将归经编码为multi-hot向量"""
    vector = [0] * len(CHANNEL_CATEGORIES)
    for channel in channel_list:
        if channel in CHANNEL_CATEGORIES:
            idx = CHANNEL_CATEGORIES.index(channel)
            vector[idx] = 1
    return vector


def load_and_process_herb_data(
    herb_xlsx_path='../../data_BSGAM/symmap_data/herb.xlsx',
    herbs_contains_csv='../../data_BSGAM/herbs_contains.csv'
):
    """
    加载并处理中药性味归经数据
    """
    print("=" * 60)
    print("V3.6中药性味归经数据预处理")
    print("=" * 60)
    
    # 加载herb.xlsx
    print(f"\n加载herb.xlsx: {herb_xlsx_path}")
    herb_data = pd.read_excel(herb_xlsx_path)
    print(f"总共 {len(herb_data)} 条中药记录")
    
    # 加载PTM映射
    print(f"\n加载herbs_contains.csv: {herbs_contains_csv}")
    herbs_mapping = pd.read_csv(herbs_contains_csv)
    print(f"PTM数据集中共 {len(herbs_mapping)} 个中药")
    
    # 处理每个中药
    herb_properties = {}
    herb_feature_vectors = {}
    
    missing_count = 0
    property_missing = 0
    flavor_missing = 0
    channel_missing = 0
    
    print("\n=== 提取和编码性味归经信息 ===")
    
    for idx, row in herbs_mapping.iterrows():
        ptm_id = int(row['PTM_id'])
        tcmhid = row['TCMHID']
        
        # 在herb.xlsx中查找对应记录
        herb_record = herb_data[herb_data['TCMHID'] == tcmhid]
        
        if len(herb_record) == 0:
            missing_count += 1
            # 无数据，使用全零向量
            herb_properties[ptm_id] = {
                'property': None,
                'flavors': [],
                'channels': []
            }
            # 全零特征向量
            feature_vector = [0] * (len(PROPERTY_CATEGORIES) + 
                                   len(FLAVOR_CATEGORIES) + 
                                   len(CHANNEL_CATEGORIES))
            herb_feature_vectors[ptm_id] = feature_vector
            continue
        
        herb_record = herb_record.iloc[0]
        
        # 提取并标准化
        property_value = normalize_property(herb_record.get('Property', ''))
        flavor_list = normalize_flavors(herb_record.get('Flavors', ''))
        channel_list = normalize_channels(herb_record.get('Attributive channel', ''))
        
        # 统计缺失
        if property_value is None:
            property_missing += 1
        if len(flavor_list) == 0:
            flavor_missing += 1
        if len(channel_list) == 0:
            channel_missing += 1
        
        # 保存原始信息
        herb_properties[ptm_id] = {
            'property': property_value,
            'flavors': flavor_list,
            'channels': channel_list,
            'tcmhid': tcmhid,
            'name': row['PTM_name']
        }
        
        # 编码为特征向量
        property_vec = encode_property(property_value)
        flavor_vec = encode_flavors(flavor_list)
        channel_vec = encode_channels(channel_list)
        
        feature_vector = property_vec + flavor_vec + channel_vec
        herb_feature_vectors[ptm_id] = feature_vector
    
    print(f"\n数据统计:")
    print(f"  完全缺失TCMHID: {missing_count}/{len(herbs_mapping)}")
    print(f"  性（Property）缺失: {property_missing}/{len(herbs_mapping)}")
    print(f"  味（Flavors）缺失: {flavor_missing}/{len(herbs_mapping)}")
    print(f"  归经（Channels）缺失: {channel_missing}/{len(herbs_mapping)}")
    
    # 显示一些示例
    print("\n=== 数据示例 ===")
    sample_ids = list(herb_properties.keys())[:5]
    for pid in sample_ids:
        info = herb_properties[pid]
        print(f"\n[PTM {pid}] {info.get('name', 'Unknown')}")
        print(f"  性: {info['property']}")
        print(f"  味: {', '.join(info['flavors']) if info['flavors'] else 'None'}")
        print(f"  归经: {', '.join(info['channels']) if info['channels'] else 'None'}")
        print(f"  特征向量维度: {len(herb_feature_vectors[pid])}")
        print(f"  非零元素: {sum(herb_feature_vectors[pid])}")
    
    return herb_properties, herb_feature_vectors


def save_processed_data(
    herb_properties,
    herb_feature_vectors,
    output_path='../../data_BSGAM/processed_herb_properties_v36.pkl'
):
    """保存处理后的数据"""
    print(f"\n=== 保存处理后的数据 ===")
    
    feature_dim = len(PROPERTY_CATEGORIES) + len(FLAVOR_CATEGORIES) + len(CHANNEL_CATEGORIES)
    
    processed_data = {
        'herb_properties': herb_properties,
        'herb_feature_vectors': herb_feature_vectors,
        'metadata': {
            'version': 'V3.6',
            'feature_dim': feature_dim,
            'property_dim': len(PROPERTY_CATEGORIES),
            'flavor_dim': len(FLAVOR_CATEGORIES),
            'channel_dim': len(CHANNEL_CATEGORIES),
            'property_categories': PROPERTY_CATEGORIES,
            'flavor_categories': FLAVOR_CATEGORIES,
            'channel_categories': CHANNEL_CATEGORIES
        }
    }
    
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    with open(output_path, 'wb') as f:
        pickle.dump(processed_data, f)
    
    print(f"数据已保存到: {output_path}")
    
    file_size_kb = os.path.getsize(output_path) / 1024
    print(f"文件大小: {file_size_kb:.2f} KB")
    print(f"特征向量维度: {feature_dim}")
    
    return processed_data


def verify_data_quality(herb_feature_vectors):
    """验证数据质量"""
    print("\n=== 数据质量验证 ===")
    
    vectors = np.array(list(herb_feature_vectors.values()))
    
    print(f"特征矩阵形状: {vectors.shape}")
    print(f"平均非零元素数: {np.mean(np.sum(vectors, axis=1)):.2f}")
    print(f"完全为零的中药数: {np.sum(np.sum(vectors, axis=1) == 0)}")
    
    # 检查各个部分的覆盖率
    property_dim = len(PROPERTY_CATEGORIES)
    flavor_dim = len(FLAVOR_CATEGORIES)
    
    property_vecs = vectors[:, :property_dim]
    flavor_vecs = vectors[:, property_dim:property_dim+flavor_dim]
    channel_vecs = vectors[:, property_dim+flavor_dim:]
    
    print(f"\n覆盖率:")
    print(f"  有性信息: {np.sum(np.sum(property_vecs, axis=1) > 0)}/{len(vectors)}")
    print(f"  有味信息: {np.sum(np.sum(flavor_vecs, axis=1) > 0)}/{len(vectors)}")
    print(f"  有归经信息: {np.sum(np.sum(channel_vecs, axis=1) > 0)}/{len(vectors)}")


def main():
    """主流程"""
    
    HERB_XLSX_PATH = '../../data_BSGAM/tcmkd_data/herb.xlsx'
    HERBS_CONTAINS_CSV = '../../data_BSGAM/herbs_contains.csv'
    OUTPUT_PATH = '../../data_BSGAM/processed_herb_properties_v36.pkl'
    
    # 步骤1: 加载和处理
    herb_properties, herb_feature_vectors = load_and_process_herb_data(
        herb_xlsx_path=HERB_XLSX_PATH,
        herbs_contains_csv=HERBS_CONTAINS_CSV
    )
    
    # 步骤2: 保存
    processed_data = save_processed_data(
        herb_properties,
        herb_feature_vectors,
        output_path=OUTPUT_PATH
    )
    
    # 步骤3: 验证
    verify_data_quality(herb_feature_vectors)
    
    print("\n" + "=" * 60)
    print("预处理完成！")
    print(f"输出文件: {OUTPUT_PATH}")
    print("=" * 60)


if __name__ == '__main__':
    main()