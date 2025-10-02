"""
V5数据预处理：构建处方超图结构
"""
import torch
import numpy as np
import pickle
from collections import defaultdict
from pathlib import Path
import json

def load_prescription_data(data_dir):
    """加载处方数据"""
    train_file = Path(data_dir) / 'splits' / 'train.txt'
    val_file = Path(data_dir) / 'splits' / 'val.txt'
    test_file = Path(data_dir) / 'splits' / 'test.txt'
    
    def parse_file(filepath):
        prescriptions = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    symptoms = list(map(int, parts[0].split()))
                    herbs = list(map(int, parts[1].split()))
                    prescriptions.append((symptoms, herbs))
        return prescriptions
    
    train_data = parse_file(train_file)
    val_data = parse_file(val_file)
    test_data = parse_file(test_file)
    
    return train_data, val_data, test_data


def build_hypergraph_structure(prescriptions, num_symptoms=390, num_herbs=811):
    """
    构建超图结构
    
    Args:
        prescriptions: List[(symptom_ids, herb_ids)]
        num_symptoms: 症状总数
        num_herbs: 中药总数
    
    Returns:
        hypergraph_dict: 超图结构的字典表示
    """
    num_nodes = num_symptoms + num_herbs
    num_hyperedges = len(prescriptions)
    
    print(f"构建超图结构...")
    print(f"  节点数: {num_nodes} (症状:{num_symptoms}, 中药:{num_herbs})")
    print(f"  超边数: {num_hyperedges}")
    
    # 构建关联矩阵的索引
    node_to_edge_indices = []  # (节点ID, 超边ID)
    edge_to_node_indices = []  # (超边ID, 节点ID)
    
    node_degrees = np.zeros(num_nodes)  # 每个节点出现在多少条超边中
    edge_degrees = np.zeros(num_hyperedges)  # 每条超边包含多少个节点
    
    for edge_id, (symptoms, herbs) in enumerate(prescriptions):
        # 症状节点
        for symptom_id in symptoms:
            node_id = symptom_id
            node_to_edge_indices.append([node_id, edge_id])
            edge_to_node_indices.append([edge_id, node_id])
            node_degrees[node_id] += 1
            edge_degrees[edge_id] += 1
        
        # 中药节点（ID偏移num_symptoms）
        for herb_id in herbs:
            node_id = num_symptoms + herb_id
            node_to_edge_indices.append([node_id, edge_id])
            edge_to_node_indices.append([edge_id, node_id])
            node_degrees[node_id] += 1
            edge_degrees[edge_id] += 1
    
    # 转换为numpy数组
    node_to_edge_indices = np.array(node_to_edge_indices, dtype=np.int64).T
    edge_to_node_indices = np.array(edge_to_node_indices, dtype=np.int64).T
    
    # 统计信息
    print(f"\n超图统计:")
    print(f"  节点平均度数: {node_degrees.mean():.2f}")
    print(f"  超边平均大小: {edge_degrees.mean():.2f}")
    print(f"  孤立节点数: {(node_degrees == 0).sum()}")
    
    # 分别统计症状和中药
    symptom_degrees = node_degrees[:num_symptoms]
    herb_degrees = node_degrees[num_symptoms:]
    print(f"  症状平均度数: {symptom_degrees[symptom_degrees > 0].mean():.2f}")
    print(f"  中药平均度数: {herb_degrees[herb_degrees > 0].mean():.2f}")
    
    hypergraph = {
        'num_nodes': num_nodes,
        'num_hyperedges': num_hyperedges,
        'num_symptoms': num_symptoms,
        'num_herbs': num_herbs,
        'node_to_edge_indices': node_to_edge_indices,
        'edge_to_node_indices': edge_to_node_indices,
        'node_degrees': node_degrees,
        'edge_degrees': edge_degrees,
        'prescriptions': prescriptions  # 保留原始数据
    }
    
    return hypergraph


def create_sparse_matrices(hypergraph):
    """
    创建稀疏矩阵用于超图卷积
    
    返回归一化的节点-超边和超边-节点关联矩阵
    """
    num_nodes = hypergraph['num_nodes']
    num_edges = hypergraph['num_hyperedges']
    
    node_to_edge_idx = hypergraph['node_to_edge_indices']
    edge_to_node_idx = hypergraph['edge_to_node_indices']
    
    node_degrees = hypergraph['node_degrees']
    edge_degrees = hypergraph['edge_degrees']
    
    # 构建PyTorch稀疏张量
    # 节点→超边矩阵 H: [num_nodes, num_edges]
    node_to_edge_values = []
    for i in range(node_to_edge_idx.shape[1]):
        node_id = node_to_edge_idx[0, i]
        edge_id = node_to_edge_idx[1, i]
        # 归一化：1 / sqrt(d_v * d_e)
        value = 1.0 / np.sqrt(node_degrees[node_id] * edge_degrees[edge_id])
        node_to_edge_values.append(value)
    
    node_to_edge = torch.sparse_coo_tensor(
        indices=torch.LongTensor(node_to_edge_idx),
        values=torch.FloatTensor(node_to_edge_values),
        size=(num_nodes, num_edges)
    )
    
    # 超边→节点矩阵 H^T: [num_edges, num_nodes]
    edge_to_node_values = []
    for i in range(edge_to_node_idx.shape[1]):
        edge_id = edge_to_node_idx[0, i]
        node_id = edge_to_node_idx[1, i]
        # 归一化：1 / sqrt(d_e * d_v)
        value = 1.0 / np.sqrt(edge_degrees[edge_id] * node_degrees[node_id])
        edge_to_node_values.append(value)
    
    edge_to_node = torch.sparse_coo_tensor(
        indices=torch.LongTensor(edge_to_node_idx),
        values=torch.FloatTensor(edge_to_node_values),
        size=(num_edges, num_nodes)
    )
    
    return node_to_edge, edge_to_node


def load_herb_components(component_file):
    """
    加载中药-成分映射
    
    Returns:
        herb_components_dict: {herb_id: [component_ids]}
        component_to_id: {component_name: component_id}
        num_components: 总成分数
    """
    with open(component_file, 'rb') as f:
        data = pickle.load(f)
    
    # data应该是 {herb_id: [component_names]}
    # 需要构建全局的成分ID映射
    all_components = set()
    for herb_id, components in data.items():
        all_components.update(components)
    
    # 按字母顺序排序，确保一致性
    all_components = sorted(list(all_components))
    component_to_id = {comp: idx for idx, comp in enumerate(all_components)}
    
    # 转换为ID形式
    herb_components_dict = {}
    for herb_id, components in data.items():
        component_ids = [component_to_id[comp] for comp in components if comp in component_to_id]
        herb_components_dict[herb_id] = component_ids
    
    print(f"\n成分数据统计:")
    print(f"  总成分数: {len(all_components)}")
    print(f"  有成分数据的中药数: {len(herb_components_dict)}")
    if herb_components_dict:
        avg_components = np.mean([len(comps) for comps in herb_components_dict.values()])
        print(f"  平均每个中药的成分数: {avg_components:.1f}")
    
    return herb_components_dict, component_to_id, len(all_components)


def main():
    """主函数：完整的预处理流程"""
    
    # 配置路径
    DATA_DIR = '/home/user/herb_recommendation_model/data'
    COMPONENT_FILE = '/home/user/herb_recommendation_model/data_molecular_v40/herb_components_mapping.pkl'
    OUTPUT_DIR = './data_hypergraph_v5'
    
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    
    print("="*60)
    print("V5数据预处理：构建处方超图")
    print("="*60)
    
    # 1. 加载处方数据
    print("\n[1/4] 加载处方数据...")
    train_data, val_data, test_data = load_prescription_data(DATA_DIR)
    print(f"  训练集: {len(train_data)}条")
    print(f"  验证集: {len(val_data)}条")
    print(f"  测试集: {len(test_data)}条")
    
    # 2. 构建超图结构（基于训练集）
    print(f"\n[2/4] 构建超图结构...")
    hypergraph = build_hypergraph_structure(train_data, num_symptoms=390, num_herbs=811)
    
    # 3. 创建稀疏矩阵
    print(f"\n[3/4] 创建稀疏关联矩阵...")
    node_to_edge, edge_to_node = create_sparse_matrices(hypergraph)
    print(f"  节点→超边矩阵: {node_to_edge.shape}")
    print(f"  超边→节点矩阵: {edge_to_node.shape}")
    
    # 4. 加载成分数据
    print(f"\n[4/4] 加载成分数据...")
    try:
        herb_components, component_to_id, num_components = load_herb_components(COMPONENT_FILE)
    except Exception as e:
        print(f"  警告: 无法加载成分数据: {e}")
        herb_components = {}
        component_to_id = {}
        num_components = 0
    
    # 保存所有数据
    print(f"\n保存预处理结果到 {OUTPUT_DIR}...")
    
    # 保存超图结构
    output_data = {
        'num_nodes': hypergraph['num_nodes'],
        'num_hyperedges': hypergraph['num_hyperedges'],
        'num_symptoms': hypergraph['num_symptoms'],
        'num_herbs': hypergraph['num_herbs'],
        'node_to_edge': node_to_edge,
        'edge_to_node': edge_to_node,
        'node_degrees': torch.FloatTensor(hypergraph['node_degrees']),
        'edge_degrees': torch.FloatTensor(hypergraph['edge_degrees'])
    }
    
    torch.save(output_data, Path(OUTPUT_DIR) / 'hypergraph_structure.pt')
    
    # 保存数据分割
    with open(Path(OUTPUT_DIR) / 'train_data.pkl', 'wb') as f:
        pickle.dump(train_data, f)
    with open(Path(OUTPUT_DIR) / 'val_data.pkl', 'wb') as f:
        pickle.dump(val_data, f)
    with open(Path(OUTPUT_DIR) / 'test_data.pkl', 'wb') as f:
        pickle.dump(test_data, f)
    
    # 保存成分数据
    component_data = {
        'herb_components': herb_components,
        'component_to_id': component_to_id,
        'num_components': num_components
    }
    with open(Path(OUTPUT_DIR) / 'component_data.pkl', 'wb') as f:
        pickle.dump(component_data, f)
    
    # 保存元信息
    metadata = {
        'num_symptoms': 390,
        'num_herbs': 811,
        'num_nodes': hypergraph['num_nodes'],
        'num_hyperedges': hypergraph['num_hyperedges'],
        'num_components': num_components,
        'num_train': len(train_data),
        'num_val': len(val_data),
        'num_test': len(test_data),
        'avg_node_degree': float(hypergraph['node_degrees'].mean()),
        'avg_edge_size': float(hypergraph['edge_degrees'].mean())
    }
    
    with open(Path(OUTPUT_DIR) / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("\n✓ 预处理完成！")
    print(f"  超图结构: {OUTPUT_DIR}/hypergraph_structure.pt")
    print(f"  训练数据: {OUTPUT_DIR}/train_data.pkl")
    print(f"  验证数据: {OUTPUT_DIR}/val_data.pkl")
    print(f"  测试数据: {OUTPUT_DIR}/test_data.pkl")
    print(f"  成分数据: {OUTPUT_DIR}/component_data.pkl")
    print(f"  元信息: {OUTPUT_DIR}/metadata.json")
    
    print("\n" + "="*60)
    print("可以开始训练V5模型了！")
    print("="*60)


if __name__ == '__main__':
    main()
