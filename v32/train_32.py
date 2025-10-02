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
from sentence_transformers import SentenceTransformer

# 导入V3.2模型
from models_32 import MultiGraphRecommenderV32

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
    """自定义混合损失函数（继承自V3）"""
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

def compute_symptom_name_similarity(symptom_names, text_encoder):
    """
    V3.2新增：计算症状名称之间的语义相似度矩阵
    用于传播对比损失
    """
    print("计算症状名称语义相似度矩阵...")
    
    # 编码所有症状名称
    name_embeddings = text_encoder.encode(symptom_names, convert_to_tensor=True)
    
    # 计算余弦相似度
    similarity_matrix = F.cosine_similarity(
        name_embeddings.unsqueeze(1), 
        name_embeddings.unsqueeze(0), 
        dim=2
    )
    
    return similarity_matrix

def propagation_contrastive_loss(weak_features, strong_features, 
                                weak_ids, strong_ids, 
                                name_similarity_matrix, tau=0.1):
    """
    V3.2核心：传播对比损失
    鼓励弱实体向语义相似的强实体学习
    """
    # 提取弱实体和强实体之间的名称相似度
    similarity_weights = name_similarity_matrix[weak_ids][:, strong_ids]
    
    # 计算特征相似度
    feature_sim = F.cosine_similarity(
        weak_features.unsqueeze(1), 
        strong_features.unsqueeze(0), 
        dim=2
    )
    
    # 对比损失：语义相似的症状应该有相似的特征
    exp_sim = torch.exp(feature_sim / tau)
    
    # 加权的正样本
    weighted_positive = exp_sim * similarity_weights
    
    # 分母：所有样本
    denominator = exp_sim.sum(dim=1, keepdim=True) + 1e-8
    
    # 损失：负对数似然
    loss = -torch.log(weighted_positive.sum(dim=1) / denominator.squeeze() + 1e-8).mean()
    
    return loss

class PrescriptionDataset(Dataset):
    """处方数据集（继承自V3）"""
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
    """评估Top-K指标（继承自V3）"""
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
    """V3.2增强：分析流形对齐初始化的效果"""
    print("\n=== 分析V3.2症状表示变化 ===")
    model.eval()
    g_sh, g_ss, g_hh = graphs
    
    with torch.no_grad():
        repr_analysis = model.get_symptom_representations(g_sh, g_ss, g_hh)
        
        initial_repr = repr_analysis['initial_representations']
        propagated_repr = repr_analysis['propagated_representations']
        
        # 计算表示变化
        change_magnitude = torch.norm(propagated_repr - initial_repr, dim=1)
        
        strong_entities = symptom_data.get('strong_entities', {})
        weak_entities = symptom_data.get('weak_entities', {})
        
        strong_ids = list(strong_entities.keys())
        weak_ids = list(weak_entities.keys())
        
        # 分析强弱实体
        strong_changes = [change_magnitude[i].item() for i in strong_ids if i < len(change_magnitude)]
        weak_changes = [change_magnitude[i].item() for i in weak_ids if i < len(change_magnitude)]
        
        # V3.2新增：分析初始表示的分布对齐情况
        strong_initial_norms = [initial_repr[i].norm().item() for i in strong_ids if i < len(initial_repr)]
        weak_initial_norms = [initial_repr[i].norm().item() for i in weak_ids if i < len(initial_repr)]
        
        print(f"强实体初始表示范数: {np.mean(strong_initial_norms):.4f} ± {np.std(strong_initial_norms):.4f}")
        print(f"弱实体初始表示范数: {np.mean(weak_initial_norms):.4f} ± {np.std(weak_initial_norms):.4f}")
        print(f"强实体表示变化: {np.mean(strong_changes):.4f} ± {np.std(strong_changes):.4f}")
        print(f"弱实体表示变化: {np.mean(weak_changes):.4f} ± {np.std(weak_changes):.4f}")
        
        # 检查流形对齐效果
        if np.abs(np.mean(strong_initial_norms) - np.mean(weak_initial_norms)) < 0.5:
            print("✔ 流形对齐成功：强弱实体初始分布接近")
        else:
            print("⚠ 流形对齐可能需要调整")
        
        if save_path:
            analysis_result = {
                'v3.2_improvements': {
                    'manifold_alignment': {
                        'strong_initial_norm_mean': float(np.mean(strong_initial_norms)),
                        'weak_initial_norm_mean': float(np.mean(weak_initial_norms)),
                        'alignment_gap': float(np.abs(np.mean(strong_initial_norms) - np.mean(weak_initial_norms)))
                    }
                },
                'propagation_analysis': {
                    'strong_avg_change': float(np.mean(strong_changes)),
                    'weak_avg_change': float(np.mean(weak_changes))
                }
            }
            
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(analysis_result, f, indent=2, ensure_ascii=False)

def main():
    # === V3.2超参数设置 ===
    SEED = 2023
    set_seed(SEED)
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EPOCHS = 200
    LEARNING_RATE = 0.001
    BATCH_SIZE = 512
    EMBEDDING_DIM = 128
    WEIGHT_DECAY = 1e-5
    ATT_HEAD_NUM = 4
    ATT_DROP = 0.0
    BCE_L = 0.025
    EARLY_STOPPING_PATIENCE = 150
    
    # === V3.2新增参数 ===
    SYMPTOM_GCN_LAYERS = 3
    PROPAGATION_LOSS_WEIGHT = 0  # 传播对比损失权重
    CONTRASTIVE_TAU = 0.1  # 对比损失温度参数
    
    PROCESSED_SYMPTOM_PATH = '../../data_BSGAM/processed_symptom_enhanced.pkl'
    GRAPH_DIR = "../../data_BSGAM/graphs_v3"
    
    # === 创建结果文件夹 ===
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"./v32_results_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    MODEL_SAVE_PATH = os.path.join(results_dir, "best_model_v32.pt")
    
    print("=== V3.2模型训练开始 ===")
    print(f"关键参数: PROPAGATION_LOSS_WEIGHT={PROPAGATION_LOSS_WEIGHT}")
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
    
    # === 加载症状增强数据和名称 ===
    symptom_data = {}
    symptom_names = []
    try:
        with open(PROCESSED_SYMPTOM_PATH, 'rb') as f:
            symptom_data = pickle.load(f)
        
        # 获取所有症状名称
        symptom_names = symptom_data.get('all_symptom_names', {})
        symptom_names = [symptom_names.get(i, f"症状{i}") for i in range(num_symptoms)]
        
        print(f"加载症状数据成功: 强实体 {len(symptom_data.get('strong_entities', {}))}, 弱实体 {len(symptom_data.get('weak_entities', {}))}")
        
    except FileNotFoundError:
        print("错误: 未找到症状增强数据")
        return

    # === V3.2新增：计算症状名称相似度矩阵 ===
    print("\n=== 准备症状名称相似度矩阵 ===")
    text_encoder_model = 'paraphrase-multilingual-MiniLM-L12-v2'
    local_model_path = "/home/zhengdenggao/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/86741b4e3f5cb7765a600d3a3d55a0f6a6cb443d"
    
    try:
        if os.path.exists(local_model_path):
            text_encoder = SentenceTransformer(local_model_path, local_files_only=True)
        else:
            text_encoder = SentenceTransformer(text_encoder_model)
        
        name_similarity_matrix = compute_symptom_name_similarity(symptom_names, text_encoder).to(DEVICE)
        print(f"名称相似度矩阵形状: {name_similarity_matrix.shape}")
        
    except Exception as e:
        print(f"计算相似度矩阵失败: {e}")
        name_similarity_matrix = None

    # === 加载图 ===
    print("\n=== 加载多视图图文件 ===")
    try:
        g_sh, _ = dgl.load_graphs(os.path.join(GRAPH_DIR, 'g_sh.bin'))
        g_ss, _ = dgl.load_graphs(os.path.join(GRAPH_DIR, 'g_ss.bin'))
        g_hh, _ = dgl.load_graphs(os.path.join(GRAPH_DIR, 'g_hh.bin'))
        
        g_sh, g_ss, g_hh = g_sh[0].to(DEVICE), g_ss[0].to(DEVICE), g_hh[0].to(DEVICE)
        graphs = (g_sh, g_ss, g_hh)
        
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
    
    # === V3.2模型初始化 ===
    print("\n=== 初始化V3.2模型 ===")
    model = MultiGraphRecommenderV32(
        num_symptoms=num_symptoms, 
        num_herbs=num_herbs, 
        embedding_dim=EMBEDDING_DIM,
        processed_symptom_path=PROCESSED_SYMPTOM_PATH,
        symptom_gcn_layers=SYMPTOM_GCN_LAYERS,
        head_num=ATT_HEAD_NUM, 
        att_drop=ATT_DROP
    ).to(DEVICE)
    
    # === 优化器和损失函数 ===
    criterion = CustomBCEWithLogitsLoss(bce_l=BCE_L)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    # === 获取强弱实体ID ===
    strong_ids = list(symptom_data.get('strong_entities', {}).keys())
    weak_ids = list(symptom_data.get('weak_entities', {}).keys())
    strong_ids = [i for i in strong_ids if i < num_symptoms]
    weak_ids = [i for i in weak_ids if i < num_symptoms]
    
    strong_ids = torch.tensor(strong_ids).to(DEVICE)
    weak_ids = torch.tensor(weak_ids).to(DEVICE)

    # === 训练前分析 ===
    if symptom_data:
        pre_training_analysis_path = os.path.join(results_dir, 'pre_training_analysis.json')
        analyze_symptom_representations(model, graphs, symptom_data, DEVICE, pre_training_analysis_path)

    # === 训练循环 ===
    print("\n=== 开始训练V3.2模型 ===")
    best_val_f1 = 0.0
    patience_counter = 0
    training_history = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        total_propagation_loss = 0
        progress_bar = tqdm(train_loader, desc=f"V3.2 Epoch {epoch+1}/{EPOCHS}")
        
        for symptoms_vec, herbs_vec in progress_bar:
            symptoms_vec, herbs_vec = symptoms_vec.to(DEVICE), herbs_vec.to(DEVICE)
            
            # 主任务损失
            scores = model(g_sh, g_ss, g_hh, symptoms_vec)
            main_loss = criterion(scores, herbs_vec)
            
            # === V3.2核心：传播对比损失 ===
            propagation_loss = torch.tensor(0.0).to(DEVICE)
            
            if name_similarity_matrix is not None and len(weak_ids) > 0 and len(strong_ids) > 0:
                # 获取传播后的症状特征
                propagated_features = model.get_symptom_propagated_features(g_ss)
                
                weak_features = propagated_features[weak_ids]
                strong_features = propagated_features[strong_ids]
                
                # 计算传播对比损失
                propagation_loss = propagation_contrastive_loss(
                    weak_features, strong_features,
                    weak_ids, strong_ids,
                    name_similarity_matrix,
                    tau=CONTRASTIVE_TAU
                )
            
            # 总损失
            total_loss_batch = main_loss + PROPAGATION_LOSS_WEIGHT * propagation_loss
            # total_loss_batch = main_loss + PROPAGATION_LOSS_WEIGHT * propagation_loss
            
            optimizer.zero_grad()
            total_loss_batch.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += main_loss.item()
            total_propagation_loss += propagation_loss.item()
            
            progress_bar.set_postfix({
                'main_loss': main_loss.item(),
                'prop_loss': propagation_loss.item()
            })
        
        avg_loss = total_loss / len(train_loader)
        avg_prop_loss = total_propagation_loss / len(train_loader)
        
        # 验证阶段
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print(f"平均训练损失: {avg_loss:.4f}, 平均传播损失: {avg_prop_loss:.4f}")
        
        val_results = evaluate_top_k(model, graphs, validation_loader, DEVICE, k_list=[10])
        val_f1_k10 = val_results['F1@10']
        print(f"验证集 F1@10: {val_f1_k10:.4f} (历史最佳: {best_val_f1:.4f})")
        
        # 记录训练历史
        epoch_info = {
            'epoch': epoch + 1,
            'train_loss': avg_loss,
            'propagation_loss': avg_prop_loss,
            'val_f1_10': val_f1_k10,
            'is_best': val_f1_k10 > best_val_f1
        }
        training_history.append(epoch_info)
        
        # 早停判断
        if val_f1_k10 > best_val_f1:
            best_val_f1 = val_f1_k10
            patience_counter = 0
            print(f"🎉 发现更好的模型，保存到 {MODEL_SAVE_PATH}")
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            
            # 在最佳模型时分析
            if symptom_data and epoch > 10:  # 训练一段时间后再分析
                analysis_path = os.path.join(results_dir, f'best_model_analysis_epoch_{epoch+1}.json')
                analyze_symptom_representations(model, graphs, symptom_data, DEVICE, analysis_path)
        else:
            patience_counter += 1
            print(f"性能未提升，Patience: {patience_counter}/{EARLY_STOPPING_PATIENCE}")
        
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print("触发早停机制，停止训练！")
            break
    
    print("\n=== V3.2训练完成 ===")
    
    # === 最终测试 ===
    print(f"\n=== 加载最佳V3.2模型进行最终评估 ===")
    if os.path.exists(MODEL_SAVE_PATH):
        final_model = MultiGraphRecommenderV32(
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
        
        print("\n=== V3.2最终性能指标 (测试集) ===")
        for metric, value in final_results.items():
            print(f"  {metric}: {value:.4f}")
        
        # 保存完整结果
        complete_results = {
            'model_version': 'V3.2',
            'experiment_timestamp': timestamp,
            'hyperparameters': {
                'embedding_dim': EMBEDDING_DIM,
                'symptom_gcn_layers': SYMPTOM_GCN_LAYERS,
                'propagation_loss_weight': PROPAGATION_LOSS_WEIGHT,
                'contrastive_tau': CONTRASTIVE_TAU,
                'learning_rate': LEARNING_RATE,
                'batch_size': BATCH_SIZE,
                'epochs_trained': epoch + 1,
                'seed': SEED
            },
            'improvements': {
                'manifold_aligned_initialization': True,
                'propagation_contrastive_loss': True
            },
            'final_metrics': convert_numpy_types(final_results),  # 转换numpy类型
            'best_validation_f1_10': float(best_val_f1),
            'training_history': convert_numpy_types(training_history)  # 转换numpy类型
        }
        
        results_file = os.path.join(results_dir, 'final_results.json')
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(complete_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n完整实验结果已保存到: {results_file}")
        
        # 最终分析
        if symptom_data:
            final_analysis_path = os.path.join(results_dir, 'final_symptom_analysis.json')
            print("\n=== 最终症状表示分析 ===")
            analyze_symptom_representations(final_model, graphs, symptom_data, DEVICE, final_analysis_path)
        
        # 对比V3和V3.2
        print(f"\n=== V3.1 vs V3.2性能对比 ===")
        print("V3.1最佳 - F1@10: ~0.2678")
        print(f"V3.2结果 - F1@10: {final_results['F1@10']:.4f}")
        improvement = (final_results['F1@10'] / 0.2678 - 1) * 100
        print(f"相对提升: {improvement:.1f}%")
        
    print(f"\n🎉 V3.2模型训练和评估完成！")
    print(f"所有结果已保存到文件夹: {results_dir}")

if __name__ == '__main__':
    main()