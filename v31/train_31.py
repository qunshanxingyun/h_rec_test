import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pickle
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import os
import dgl
import random
from datetime import datetime
import json

# === V3.1改进：导入V3.1模型 ===
from models_31 import MultiGraphRecommenderV31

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
    """
    自定义混合损失函数（继承自V3，无变化）
    """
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
    """处方数据集（继承自V3，无变化）"""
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
    """评估Top-K指标（继承自V3，无变化）"""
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

def analyze_symptom_representations(model, graphs, symptom_data, device, save_path=None):
    """
    V3.1新增：分析症状表示的变化，验证图传播效果
    """
    print("\n=== 分析症状表示变化 ===")
    model.eval()
    g_sh, g_ss, g_hh = graphs
    
    with torch.no_grad():
        repr_analysis = model.get_symptom_representations(g_sh, g_ss, g_hh)
        
        initial_repr = repr_analysis['initial_representations']  # [390, embedding_dim]
        propagated_repr = repr_analysis['propagated_representations']
        
        # 计算表示变化的统计信息
        change_magnitude = torch.norm(propagated_repr - initial_repr, dim=1)  # [390]
        
        strong_entities = symptom_data.get('strong_entities', {})
        weak_entities = symptom_data.get('weak_entities', {})
        
        strong_ids = list(strong_entities.keys())
        weak_ids = list(weak_entities.keys())
        
        # 分别分析强实体和弱实体的变化
        strong_changes = [change_magnitude[i].item() for i in strong_ids if i < len(change_magnitude)]
        weak_changes = [change_magnitude[i].item() for i in weak_ids if i < len(change_magnitude)]
        
        print(f"强实体平均表示变化: {np.mean(strong_changes):.4f} ± {np.std(strong_changes):.4f}")
        print(f"弱实体平均表示变化: {np.mean(weak_changes):.4f} ± {np.std(weak_changes):.4f}")
        
        # 弱实体应该有更大的变化，因为它们从零初始化开始学习
        if np.mean(weak_changes) > np.mean(strong_changes):
            print("✓ 符合预期：弱实体的表示变化更大，说明图传播起作用")
        else:
            print("⚠ 需要关注：弱实体的表示变化较小，图传播效果可能不够")
        
        # 保存详细分析结果
        if save_path:
            analysis_result = {
                'strong_entity_changes': {str(k): change_magnitude[k].item() for k in strong_ids if k < len(change_magnitude)},
                'weak_entity_changes': {str(k): change_magnitude[k].item() for k in weak_ids if k < len(change_magnitude)},
                'summary': {
                    'strong_avg_change': float(np.mean(strong_changes)),
                    'strong_std_change': float(np.std(strong_changes)),
                    'weak_avg_change': float(np.mean(weak_changes)),
                    'weak_std_change': float(np.std(weak_changes)),
                    'total_symptoms': len(change_magnitude),
                    'strong_count': len(strong_changes),
                    'weak_count': len(weak_changes)
                }
            }
            
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(analysis_result, f, indent=2, ensure_ascii=False)
            
            print(f"详细分析结果已保存到: {save_path}")

def main():
    # === V3.1超参数设置 ===
    SEED = 2023
    set_seed(SEED)
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EPOCHS = 200
    LEARNING_RATE = 0.001  # 可能需要调整
    BATCH_SIZE = 512
    EMBEDDING_DIM = 128
    WEIGHT_DECAY = 1e-5
    ATT_HEAD_NUM = 4
    ATT_DROP = 0.0
    BCE_L = 0.025
    EARLY_STOPPING_PATIENCE = 15
    
    # === V3.1新增参数 ===
    SYMPTOM_GCN_LAYERS = 4  # V3.1改进：增加症状GCN层数
    PROCESSED_SYMPTOM_PATH = '../../data_BSGAM/processed_symptom_enhanced.pkl'
    
    GRAPH_DIR = "../../data_BSGAM/graphs_v3"
    
    # === 创建独立结果文件夹 ===
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"./v31_results_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    MODEL_SAVE_PATH = os.path.join(results_dir, "best_model_v31.pt")
    
    print("=== V3.1模型训练开始 ===")
    print(f"关键参数: SYMPTOM_GCN_LAYERS={SYMPTOM_GCN_LAYERS}, EMBEDDING_DIM={EMBEDDING_DIM}")
    print(f"使用设备: {DEVICE}")

    # === 加载数据 ===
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
    
    print(f"训练集: {len(train_data)}, 验证集: {len(validation_data)}, 测试集: {len(test_data)}")

    # === V3.1新增：加载症状增强数据用于分析 ===
    symptom_data = {}
    try:
        with open(PROCESSED_SYMPTOM_PATH, 'rb') as f:
            symptom_data = pickle.load(f)
        print(f"成功加载症状增强数据: 强实体 {len(symptom_data.get('strong_entities', {}))}")
    except FileNotFoundError:
        print("警告: 未找到症状增强数据，跳过增强分析")

    # === 加载图 ===
    print("\n=== 加载多视图图文件 ===")
    try:
        g_sh, _ = dgl.load_graphs(os.path.join(GRAPH_DIR, 'g_sh.bin'))
        g_ss, _ = dgl.load_graphs(os.path.join(GRAPH_DIR, 'g_ss.bin'))
        g_hh, _ = dgl.load_graphs(os.path.join(GRAPH_DIR, 'g_hh.bin'))
        
        g_sh, g_ss, g_hh = g_sh[0].to(DEVICE), g_ss[0].to(DEVICE), g_hh[0].to(DEVICE)
        graphs = (g_sh, g_ss, g_hh)
        
        print(f"图加载成功:")
        print(f"  G_sh: {g_sh.num_nodes()} 节点, {g_sh.num_edges()} 边")
        print(f"  G_ss: {g_ss.num_nodes()} 节点, {g_ss.num_edges()} 边")
        print(f"  G_hh: {g_hh.num_nodes()} 节点, {g_hh.num_edges()} 边")
        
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
    
    # === V3.1模型初始化 ===
    print("\n=== 初始化V3.1模型 ===")
    model = MultiGraphRecommenderV31(
        num_symptoms=num_symptoms, 
        num_herbs=num_herbs, 
        embedding_dim=EMBEDDING_DIM,
        processed_symptom_path=PROCESSED_SYMPTOM_PATH,  # V3.1新增
        symptom_gcn_layers=SYMPTOM_GCN_LAYERS,  # V3.1新增
        head_num=ATT_HEAD_NUM, 
        att_drop=ATT_DROP
    ).to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数数量: {total_params:,}")
    
    # === 优化器和损失函数 ===
    criterion = CustomBCEWithLogitsLoss(bce_l=BCE_L)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # === 训练循环 ===
    print("\n=== 开始训练V3.1模型 ===")
    best_val_f1 = 0.0
    patience_counter = 0
    training_history = []

    for epoch in range(EPOCHS):
        # 训练阶段
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"V3.1 Epoch {epoch+1}/{EPOCHS}")
        
        for symptoms_vec, herbs_vec in progress_bar:
            symptoms_vec, herbs_vec = symptoms_vec.to(DEVICE), herbs_vec.to(DEVICE)
            
            scores = model(g_sh, g_ss, g_hh, symptoms_vec)
            loss = criterion(scores, herbs_vec)
            
            optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪（V3.1可能需要，因为有更深的GCN）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())
            
        avg_loss = total_loss / len(train_loader)
        
        # 验证阶段
        print(f"\nEpoch {epoch+1}/{EPOCHS} - 平均训练损失: {avg_loss:.4f}")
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
        training_history.append(epoch_info)
        
        # 早停判断
        if val_f1_k10 > best_val_f1:
            best_val_f1 = val_f1_k10
            patience_counter = 0
            print(f"🎉 发现更好的模型！保存到 {MODEL_SAVE_PATH}")
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            
            # === V3.1新增：在最佳模型时分析表示变化 ===
            if symptom_data:
                analysis_path = os.path.join(results_dir, f'symptom_analysis_epoch_{epoch+1}.json')
                analyze_symptom_representations(model, graphs, symptom_data, DEVICE, analysis_path)
        else:
            patience_counter += 1
            print(f"性能未提升，Patience: {patience_counter}/{EARLY_STOPPING_PATIENCE}")
        
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print("触发早停机制，停止训练！")
            break
            
    print("\n=== V3.1训练完成 ===")
            
    # === 最终测试 ===
    print(f"\n=== 加载最佳V3.1模型进行最终评估 ===")
    if os.path.exists(MODEL_SAVE_PATH):
        final_model = MultiGraphRecommenderV31(
            num_symptoms=num_symptoms, 
            num_herbs=num_herbs, 
            embedding_dim=EMBEDDING_DIM,
            processed_symptom_path=PROCESSED_SYMPTOM_PATH,
            symptom_gcn_layers=SYMPTOM_GCN_LAYERS,
            head_num=ATT_HEAD_NUM,
            att_drop=ATT_DROP
        ).to(DEVICE)
        
        final_model.load_state_dict(torch.load(MODEL_SAVE_PATH))
        final_results = evaluate_top_k(final_model, graphs, test_loader, DEVICE)
        
        print("\n=== V3.1最终性能指标 (测试集) ===")
        for metric, value in final_results.items():
            print(f"  {metric}: {value:.4f}")
        
        # === 保存完整结果 ===
        results_file = os.path.join(results_dir, 'final_results.json')
        
        # 修复JSON序列化问题：转换numpy类型
        def convert_numpy_types(obj):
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
        
        complete_results = {
            'model_version': 'V3.1',
            'experiment_timestamp': timestamp,
            'hyperparameters': {
                'embedding_dim': EMBEDDING_DIM,
                'symptom_gcn_layers': SYMPTOM_GCN_LAYERS,
                'learning_rate': LEARNING_RATE,
                'batch_size': BATCH_SIZE,
                'epochs_trained': epoch + 1,
                'early_stopping_patience': EARLY_STOPPING_PATIENCE,
                'seed': SEED
            },
            'final_metrics': convert_numpy_types(final_results),
            'best_validation_f1_10': float(best_val_f1),
            'training_history': convert_numpy_types(training_history),
            'data_info': {
                'total_symptoms': num_symptoms,
                'total_herbs': num_herbs,
                'train_size': len(train_data),
                'val_size': len(validation_data),  
                'test_size': len(test_data)
            }
        }
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(complete_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n完整实验结果已保存到: {results_file}")
        
        # === V3.1最终表示分析 ===
        if symptom_data:
            final_analysis_path = os.path.join(results_dir, 'final_symptom_analysis.json')
            print("\n=== 最终症状表示分析 ===")
            analyze_symptom_representations(final_model, graphs, symptom_data, DEVICE, final_analysis_path)
        
    else:
        print("错误: 未找到保存的最佳模型")

    print(f"\n🎉 V3.1模型训练和评估完成！")
    print(f"所有结果已保存到文件夹: {results_dir}")
    
    # 输出V3对比结果供参考
    print(f"\n=== V3 vs V3.1性能对比 ===")
    print("V3基线 - F1@5: 0.2347, F1@10: 0.2655, F1@20: 0.2451")
    if os.path.exists(MODEL_SAVE_PATH):
        print(f"V3.1结果 - F1@5: {final_results['F1@5']:.4f}, F1@10: {final_results['F1@10']:.4f}, F1@20: {final_results['F1@20']:.4f}")
        print(f"相对提升 - F1@5: {(final_results['F1@5']/0.2347-1)*100:.1f}%, F1@10: {(final_results['F1@10']/0.2655-1)*100:.1f}%, F1@20: {(final_results['F1@20']/0.2451-1)*100:.1f}%")

if __name__ == '__main__':
    main()