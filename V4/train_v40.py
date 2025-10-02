import torch
import torch.nn as nn
import torch.nn.functional as F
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

# 导入V4.0模型
from models_v40 import MultiGraphRecommenderV40, log_view_weights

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
    """固定所有随机种子以确保实验可复现"""
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class CustomBCEWithLogitsLoss(nn.Module):
    """自定义混合损失函数（继承自V3.2.1）"""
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
    """处方数据集（继承自V3.2.1）"""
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
    """评估Top-K指标（继承自V3.2.1）"""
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

def analyze_molecular_contribution(model, epoch_info):
    """分析分子视图的贡献"""
    weights = model.get_view_weights()
    molecular_weight = weights['herb']['molecular']
    molecular_coverage = weights['molecular_coverage']
    
    epoch_info.update({
        'molecular_weight': molecular_weight,
        'molecular_coverage': molecular_coverage,
        'herb_weights': weights['herb']
    })
    
    return epoch_info

def main():
    # === V4.0超参数设置 ===
    SEED = 2023
    set_seed(SEED)
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EPOCHS = 200
    LEARNING_RATE = 0.001
    BATCH_SIZE = 512
    EMBEDDING_DIM = 128
    WEIGHT_DECAY = 1e-5
    BCE_L = 0.025
    EARLY_STOPPING_PATIENCE = 150
    
    # === V4.0特有路径 ===
    MOLECULAR_DATA_PATH = 'data_molecular_v40/herb_molecular_summary.pkl'
    GRAPH_DIR = "../../../data_BSGAM/graphs_v3"
    
    # === 创建结果文件夹 ===
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"./v40_results_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    MODEL_SAVE_PATH = os.path.join(results_dir, "best_model_v40.pt")
    
    print("=== V4.0模型训练开始 ===")
    print(f"分子数据路径: {MOLECULAR_DATA_PATH}")
    print(f"使用设备: {DEVICE}")

    # === 加载数据 ===
    try:
        with open('../../../data_BSGAM/processed_data_bsgam_split.pkl', 'rb') as f:
            data = pickle.load(f)
    except FileNotFoundError:
        print("错误: 未找到数据文件")
        return

    train_data = data['train']
    validation_data = data['validation']
    test_data = data['test']
    num_symptoms = data['num_symptoms']
    num_herbs = data['num_herbs']
    
    print(f"数据集大小 - 训练: {len(train_data)}, 验证: {len(validation_data)}, 测试: {len(test_data)}")
    print(f"症状数: {num_symptoms}, 中药数: {num_herbs}")

    # === 加载图 ===
    print("\n=== 加载多视图图文件 ===")
    try:
        g_sh, _ = dgl.load_graphs(os.path.join(GRAPH_DIR, 'g_sh.bin'))
        g_ss, _ = dgl.load_graphs(os.path.join(GRAPH_DIR, 'g_ss.bin'))
        g_hh, _ = dgl.load_graphs(os.path.join(GRAPH_DIR, 'g_hh.bin'))
        
        g_sh, g_ss, g_hh = g_sh[0].to(DEVICE), g_ss[0].to(DEVICE), g_hh[0].to(DEVICE)
        graphs = (g_sh, g_ss, g_hh)
        print("图加载成功")
        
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
    
    # === V4.0模型初始化 ===
    print("\n=== 初始化V4.0模型 ===")
    model = MultiGraphRecommenderV40(
        num_symptoms=num_symptoms,
        num_herbs=num_herbs,
        embedding_dim=EMBEDDING_DIM
    ).to(DEVICE)
    
    # === 加载分子数据 ===
    print(f"\n=== 加载分子摘要数据 ===")
    molecular_loaded = model.load_molecular_data(MOLECULAR_DATA_PATH)
    if not molecular_loaded:
        print("警告: 分子数据加载失败，将使用默认嵌入")
    
    # 显示模型信息
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数总数: {total_params:,}")
    
    # 显示初始权重
    initial_weights = model.get_view_weights()
    print(f"\n初始视图权重:")
    print(f"  症状侧 - G_sh: {initial_weights['symptom']['G_sh']:.4f}, G_ss: {initial_weights['symptom']['G_ss']:.4f}")
    print(f"  中药侧 - G_sh: {initial_weights['herb']['G_sh']:.4f}, G_hh: {initial_weights['herb']['G_hh']:.4f}")
    print(f"          分子视图: {initial_weights['herb']['molecular']:.4f}, 传统嵌入: {initial_weights['herb']['traditional']:.4f}")
    print(f"  分子覆盖率: {initial_weights['molecular_coverage']:.1%}")
    
    # === 优化器和损失函数 ===
    criterion = CustomBCEWithLogitsLoss(bce_l=BCE_L)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # === 训练循环 ===
    print("\n=== 开始训练V4.0模型 ===")
    best_val_f1 = 0.0
    patience_counter = 0
    training_history = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"V4.0 Epoch {epoch+1}/{EPOCHS}")
        
        for symptoms_vec, herbs_vec in progress_bar:
            symptoms_vec, herbs_vec = symptoms_vec.to(DEVICE), herbs_vec.to(DEVICE)
            
            # 前向传播
            scores = model(g_sh, g_ss, g_hh, symptoms_vec)
            loss = criterion(scores, herbs_vec)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(train_loader)
        
        # 验证阶段
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print(f"平均训练损失: {avg_loss:.4f}")
        
        val_results = evaluate_top_k(model, graphs, validation_loader, DEVICE, k_list=[10])
        val_f1_k10 = val_results['F1@10']
        print(f"验证集 F1@10: {val_f1_k10:.4f} (历史最佳: {best_val_f1:.4f})")
        
        # 记录训练历史
        epoch_info = {
            'epoch': epoch + 1,
            'train_loss': avg_loss,
            'val_f1_10': val_f1_k10,
            'is_best': val_f1_k10 > best_val_f1
        }
        
        # V4.0特有：分析分子贡献
        epoch_info = analyze_molecular_contribution(model, epoch_info)
        training_history.append(epoch_info)
        
        # 每10轮显示权重变化
        if epoch % 10 == 0:
            log_view_weights(model, epoch)
        
        # 早停判断
        if val_f1_k10 > best_val_f1:
            best_val_f1 = val_f1_k10
            patience_counter = 0
            print(f"🎉 发现更好的模型，保存到 {MODEL_SAVE_PATH}")
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
        else:
            patience_counter += 1
            print(f"性能未提升，Patience: {patience_counter}/{EARLY_STOPPING_PATIENCE}")
        
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print("触发早停机制，停止训练！")
            break
        
    print("\n=== V4.0训练完成 ===")
    
    # === 最终测试 ===
    print(f"\n=== 加载最佳V4.0模型进行最终评估 ===")
    if os.path.exists(MODEL_SAVE_PATH):
        final_model = MultiGraphRecommenderV40(
            num_symptoms=num_symptoms,
            num_herbs=num_herbs,
            embedding_dim=EMBEDDING_DIM
        ).to(DEVICE)
        
        final_model.load_state_dict(torch.load(MODEL_SAVE_PATH))
        final_model.load_molecular_data(MOLECULAR_DATA_PATH)  # 重新加载分子数据
        
        final_results = evaluate_top_k(final_model, graphs, test_loader, DEVICE)
        final_weights = final_model.get_view_weights()
        
        print("\n=== V4.0最终性能指标 (测试集) ===")
        for metric, value in final_results.items():
            print(f"  {metric}: {value:.4f}")
        
        print(f"\n=== V4.0最终视图权重 ===")
        print(f"  症状侧 - G_sh: {final_weights['symptom']['G_sh']:.4f}, G_ss: {final_weights['symptom']['G_ss']:.4f}")
        print(f"  中药侧 - G_sh: {final_weights['herb']['G_sh']:.4f}, G_hh: {final_weights['herb']['G_hh']:.4f}")
        print(f"          分子视图: {final_weights['herb']['molecular']:.4f}, 传统嵌入: {final_weights['herb']['traditional']:.4f}")
        print(f"  分子覆盖率: {final_weights['molecular_coverage']:.1%}")
        
        # 保存完整结果
        complete_results = {
            'model_version': 'V4.0',
            'experiment_timestamp': timestamp,
            'hyperparameters': {
                'embedding_dim': EMBEDDING_DIM,
                'learning_rate': LEARNING_RATE,
                'batch_size': BATCH_SIZE,
                'epochs_trained': epoch + 1,
                'seed': SEED
            },
            'improvements': {
                'molecular_summary_view': True,
                'adaptive_view_weighting': True,
                'four_view_fusion': True
            },
            'final_metrics': convert_numpy_types(final_results),
            'best_validation_f1_10': float(best_val_f1),
            'final_view_weights': final_weights,
            'molecular_info': {
                'molecular_coverage': final_weights['molecular_coverage'],
                'molecular_weight': final_weights['herb']['molecular'],
                'data_source': MOLECULAR_DATA_PATH
            },
            'training_history': convert_numpy_types(training_history)
        }
        
        results_file = os.path.join(results_dir, 'final_results.json')
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(complete_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n完整实验结果已保存到: {results_file}")
        
        # 对比基线
        print(f"\n=== 性能对比 ===")
        print(f"V3.2.1 (自适应加权): F1@10 = 0.2705")
        print(f"V4.0 (分子摘要):     F1@10 = {final_results['F1@10']:.4f} ({(final_results['F1@10']/0.2705-1)*100:+.1f}%)")
        
        # 分子视图分析
        molecular_weight = final_weights['herb']['molecular']
        if molecular_weight > 0.15:
            print("✓ 分子视图权重显著(>15%)，化学信息有重要贡献")
        elif molecular_weight > 0.08:
            print("◐ 分子视图权重中等(8-15%)，化学信息有一定帮助")
        else:
            print("✗ 分子视图权重较低(<8%)，化学信息贡献有限")
        
    else:
        print("错误: 未找到保存的最佳模型")
    
    print(f"\n🎉 V4.0模型训练和评估完成！")
    print(f"所有结果已保存到文件夹: {results_dir}")


if __name__ == '__main__':
    main()
