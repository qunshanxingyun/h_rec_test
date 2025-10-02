"""
V3.6模型训练脚本
中药性味归经特征 + 自适应视图加权
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pickle
from tqdm import tqdm
import os
import dgl
import random
from datetime import datetime
import json

# 导入V3.6模型
from models_36 import MultiGraphRecommenderV36


def convert_numpy_types(obj):
    """转换numpy类型为Python原生类型，用于JSON序列化"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(v) for v in obj]
    return obj


def set_seed(seed):
    """固定随机种子确保可复现"""
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CustomBCEWithLogitsLoss(nn.Module):
    """自定义混合损失函数"""
    def __init__(self, bce_l=0.025):
        super(CustomBCEWithLogitsLoss, self).__init__()
        self.bce_l = bce_l

    def forward(self, logits, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
        
        probs = torch.sigmoid(logits)
        top20_probs, top20_indices = torch.topk(probs, 20, dim=1)
        top20_targets = torch.gather(targets, 1, top20_indices)
        top20_bce_loss = nn.functional.binary_cross_entropy(top20_probs, top20_targets)

        total_loss = bce_loss + self.bce_l * top20_bce_loss
        return total_loss


class PrescriptionDataset(Dataset):
    """处方数据集"""
    def __init__(self, data, num_symptoms, num_herbs):
        self.data = data
        self.num_symptoms = num_symptoms
        self.num_herbs = num_herbs
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        prescription = self.data[idx]
        
        symptom_vector = torch.zeros(self.num_symptoms)
        symptom_vector[prescription['symptoms']] = 1.0
        
        herb_vector = torch.zeros(self.num_herbs)
        herb_vector[prescription['herbs']] = 1.0
        
        return symptom_vector, herb_vector


def evaluate_top_k(model, graphs, data_loader, device, k_list=[5, 10, 20]):
    """评估Top-K指标"""
    model.eval()
    g_sh, g_ss, g_hh = graphs
    
    all_precision = {k: [] for k in k_list}
    all_recall = {k: [] for k in k_list}
    
    with torch.no_grad():
        for symptoms_vec, herbs_vec in data_loader:
            symptoms_vec = symptoms_vec.to(device)
            
            scores = model(g_sh, g_ss, g_hh, symptoms_vec)
            
            for i in range(scores.shape[0]):
                true_herbs = herbs_vec[i].nonzero(as_tuple=True)[0]
                if len(true_herbs) == 0:
                    continue
                
                for k in k_list:
                    _, top_k_herbs = torch.topk(scores[i], k)
                    correct_herbs = np.intersect1d(top_k_herbs.cpu().numpy(), true_herbs.numpy())
                    
                    precision = len(correct_herbs) / k
                    recall = len(correct_herbs) / len(true_herbs)
                    
                    all_precision[k].append(precision)
                    all_recall[k].append(recall)
    
    results = {}
    for k in k_list:
        if all_precision[k]:
            avg_precision = np.mean(all_precision[k])
            avg_recall = np.mean(all_recall[k])
            f1_score = 2 * avg_precision * avg_recall / (avg_precision + avg_recall) if (avg_precision + avg_recall) > 0 else 0
            
            results[f'P@{k}'] = avg_precision
            results[f'R@{k}'] = avg_recall
            results[f'F1@{k}'] = f1_score
        else:
            results[f'P@{k}'] = 0.0
            results[f'R@{k}'] = 0.0
            results[f'F1@{k}'] = 0.0
    
    return results


def main():
    # === 超参数设置 ===
    SEED = 2023
    set_seed(SEED)
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EPOCHS = 200
    LEARNING_RATE = 0.001
    BATCH_SIZE = 512
    EMBEDDING_DIM = 128
    WEIGHT_DECAY = 1e-5
    BCE_L = 0.025
    
    # V3.6特定参数
    SYMPTOM_GCN_LAYERS = 3
    PROCESSED_HERB_PATH = '../../data_BSGAM/processed_herb_properties_v36.pkl'
    GRAPH_DIR = "../../data_BSGAM/graphs_v3"
    
    # 创建结果文件夹
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"./v36_results_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    MODEL_SAVE_PATH = os.path.join(results_dir, "best_model_v36.pt")
    
    print("=" * 60)
    print("V3.6模型训练开始（中药性味归经特征）")
    print("=" * 60)
    print(f"时间戳: {timestamp}")
    print(f"使用设备: {DEVICE}")
    print(f"结果保存到: {results_dir}")
    
    # === 加载数据 ===
    print("\n=== 加载处方数据 ===")
    try:
        with open('../../data_BSGAM/processed_data_bsgam_split.pkl', 'rb') as f:
            data = pickle.load(f)
    except FileNotFoundError:
        print("错误: 未找到数据文件")
        return

    train_data = data['train']
    validation_data = data['validation']
    test_data = data['test']
    num_symptoms = data['num_symptoms']
    num_herbs = data['num_herbs']
    
    print(f"训练集: {len(train_data)} 样本")
    print(f"验证集: {len(validation_data)} 样本")
    print(f"测试集: {len(test_data)} 样本")
    print(f"症状数: {num_symptoms}, 中药数: {num_herbs}")
    
    # === 加载图 ===
    print("\n=== 加载多视图图文件 ===")
    try:
        g_sh, _ = dgl.load_graphs(os.path.join(GRAPH_DIR, 'g_sh.bin'))
        g_ss, _ = dgl.load_graphs(os.path.join(GRAPH_DIR, 'g_ss.bin'))
        g_hh, _ = dgl.load_graphs(os.path.join(GRAPH_DIR, 'g_hh.bin'))
        
        g_sh, g_ss, g_hh = g_sh[0].to(DEVICE), g_ss[0].to(DEVICE), g_hh[0].to(DEVICE)
        graphs = (g_sh, g_ss, g_hh)
        
        print(f"G_sh: {g_sh}")
        print(f"G_ss: {g_ss}")
        print(f"G_hh: {g_hh}")
        
    except Exception as e:
        print(f"错误: 加载图文件失败 - {e}")
        return
    
    # === 创建数据加载器 ===
    train_dataset = PrescriptionDataset(train_data, num_symptoms, num_herbs)
    validation_dataset = PrescriptionDataset(validation_data, num_symptoms, num_herbs)
    test_dataset = PrescriptionDataset(test_data, num_symptoms, num_herbs)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # === V3.6模型初始化 ===
    print("\n=== 初始化V3.6模型 ===")
    model = MultiGraphRecommenderV36(
        num_symptoms=num_symptoms,
        num_herbs=num_herbs,
        embedding_dim=EMBEDDING_DIM,
        processed_herb_path=PROCESSED_HERB_PATH,
        symptom_gcn_layers=SYMPTOM_GCN_LAYERS
    ).to(DEVICE)
    
    # 显示初始视图权重
    print("\n初始视图权重:")
    weights = model.get_view_weights()
    print(f"  症状侧 - G_sh: {weights['symptom']['G_sh']:.4f}, G_ss: {weights['symptom']['G_ss']:.4f}")
    print(f"  中药侧 - G_sh: {weights['herb']['G_sh']:.4f}, G_hh: {weights['herb']['G_hh']:.4f}")
    
    # 参数统计
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数数量: {total_params:,}")
    
    # === 优化器和损失函数 ===
    criterion = CustomBCEWithLogitsLoss(bce_l=BCE_L)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    # === 训练循环 ===
    print("\n" + "=" * 60)
    print("开始训练V3.6模型")
    print("=" * 60)
    
    best_val_f1 = 0.0
    training_history = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for symptoms_vec, herbs_vec in progress_bar:
            symptoms_vec, herbs_vec = symptoms_vec.to(DEVICE), herbs_vec.to(DEVICE)
            
            scores = model(g_sh, g_ss, g_hh, symptoms_vec)
            loss = criterion(scores, herbs_vec)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())
        
        avg_loss = total_loss / len(train_loader)
        
        # 验证阶段
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print(f"平均训练损失: {avg_loss:.4f}")
        
        val_results = evaluate_top_k(model, graphs, validation_loader, DEVICE, k_list=[10])
        val_f1_k10 = val_results['F1@10']
        print(f"验证集 F1@10: {val_f1_k10:.4f} (历史最佳: {best_val_f1:.4f})")
        
        # 监控视图权重演化
        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            weights = model.get_view_weights()
            print(f"[Epoch {epoch+1}] 视图权重:")
            print(f"  症状侧 - G_sh: {weights['symptom']['G_sh']:.4f}, G_ss: {weights['symptom']['G_ss']:.4f}")
            print(f"  中药侧 - G_sh: {weights['herb']['G_sh']:.4f}, G_hh: {weights['herb']['G_hh']:.4f}")
        
        # 记录训练历史
        epoch_info = {
            'epoch': int(epoch + 1),
            'train_loss': float(avg_loss),
            'val_f1_10': float(val_f1_k10),
            'is_best': bool(val_f1_k10 > best_val_f1)
        }
        
        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            epoch_info['view_weights'] = model.get_view_weights()
        
        training_history.append(epoch_info)
        
        # 保存最佳模型
        if val_f1_k10 > best_val_f1:
            best_val_f1 = val_f1_k10
            print(f"发现更好的模型，保存到 {MODEL_SAVE_PATH}")
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
    
    print("\n" + "=" * 60)
    print("训练完成")
    print("=" * 60)
    
    # === 最终测试 ===
    print(f"\n=== 加载最佳V3.6模型进行最终评估 ===")
    if os.path.exists(MODEL_SAVE_PATH):
        final_model = MultiGraphRecommenderV36(
            num_symptoms=num_symptoms,
            num_herbs=num_herbs,
            embedding_dim=EMBEDDING_DIM,
            processed_herb_path=PROCESSED_HERB_PATH,
            symptom_gcn_layers=SYMPTOM_GCN_LAYERS
        ).to(DEVICE)
        
        final_model.load_state_dict(torch.load(MODEL_SAVE_PATH))
        final_results = evaluate_top_k(final_model, graphs, test_loader, DEVICE)
        
        print("\n=== V3.6最终性能指标 (测试集) ===")
        for metric, value in final_results.items():
            print(f"  {metric}: {value:.4f}")
        
        # 显示最终视图权重
        print("\n=== 最终视图权重 ===")
        final_weights = final_model.get_view_weights()
        print(f"症状侧 - G_sh: {final_weights['symptom']['G_sh']:.4f}, G_ss: {final_weights['symptom']['G_ss']:.4f}")
        print(f"中药侧 - G_sh: {final_weights['herb']['G_sh']:.4f}, G_hh: {final_weights['herb']['G_hh']:.4f}")
        
        # 保存完整结果
        complete_results = {
            'model_version': 'V3.6',
            'experiment_timestamp': timestamp,
            'hyperparameters': {
                'embedding_dim': EMBEDDING_DIM,
                'symptom_gcn_layers': SYMPTOM_GCN_LAYERS,
                'learning_rate': LEARNING_RATE,
                'batch_size': BATCH_SIZE,
                'epochs_trained': EPOCHS,
                'seed': SEED
            },
            'improvements': {
                'herb_property_features': True,
                'adaptive_view_weighting': True,
                'symptom_random_init': True
            },
            'final_metrics': {k: float(v) for k, v in final_results.items()},
            'best_validation_f1_10': float(best_val_f1),
            'final_view_weights': final_weights,
            'training_history': training_history
        }
        
        results_file = os.path.join(results_dir, 'final_results.json')
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(convert_numpy_types(complete_results), f, indent=2, ensure_ascii=False)
        
        print(f"\n完整实验结果已保存到: {results_file}")
        
        # 对比基线
        print(f"\n=== 性能对比 ===")
        print(f"V3.2.1 (随机初始化): F1@10 = 0.2705")
        print(f"V3.6 (性味归经):     F1@10 = {final_results['F1@10']:.4f} ({(final_results['F1@10']/0.2705-1)*100:+.1f}%)")
        
    else:
        print("错误: 未找到保存的最佳模型")
    
    print(f"\nV3.6模型训练和评估完成")
    print(f"所有结果已保存到文件夹: {results_dir}")


if __name__ == '__main__':
    main()