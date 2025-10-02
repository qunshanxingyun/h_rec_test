import torch
import torch.nn as nn
import dgl
import pickle
import numpy as np

class MolecularViewEncoder(nn.Module):
    """分子摘要视图编码器"""
    
    def __init__(self, embedding_dim=128):
        super(MolecularViewEncoder, self).__init__()
        
        self.embedding_dim = embedding_dim
        
        # 分子特征维度（基于预处理结果）
        # 数值特征：32个分子描述符统计特征 + 3个成分统计 + 7个指纹统计 = 42维
        self.molecular_feature_dim = 42
        
        # 分子特征编码器
        self.molecular_encoder = nn.Sequential(
            nn.Linear(self.molecular_feature_dim, embedding_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim, embedding_dim)
        )
        
        # 用于处理缺失分子数据的默认嵌入
        self.default_molecular_embedding = nn.Parameter(
            torch.randn(embedding_dim) * 0.1
        )
        
        # 批归一化
        self.bn = nn.BatchNorm1d(embedding_dim)
        self.tanh = nn.Tanh()
        
    def _summary_to_vector(self, mol_summary):
        """将分子摘要字典转换为固定长度向量"""
        features = []
        
        # 分子描述符统计特征（32维）
        descriptor_keys = [
            'mw_mean', 'mw_max', 'mw_min', 'mw_std',
            'logp_mean', 'logp_max', 'logp_min', 'logp_std',
            'hbd_mean', 'hbd_max', 'hbd_min', 'hbd_std',
            'hba_mean', 'hba_max', 'hba_min', 'hba_std',
            'tpsa_mean', 'tpsa_max', 'tpsa_min', 'tpsa_std',
            'rotatable_bonds_mean', 'rotatable_bonds_max', 'rotatable_bonds_min', 'rotatable_bonds_std',
            'aromatic_rings_mean', 'aromatic_rings_max', 'aromatic_rings_min', 'aromatic_rings_std',
            'heavy_atoms_mean', 'heavy_atoms_max', 'heavy_atoms_min', 'heavy_atoms_std'
        ]
        
        for key in descriptor_keys:
            features.append(mol_summary.get(key, 0.0))
        
        # 成分统计信息（3维）
        features.extend([
            mol_summary.get('component_count', 0),
            mol_summary.get('total_components', 0),
            mol_summary.get('valid_ratio', 0.0)
        ])
        
        # 分子指纹统计特征（7维）
        fingerprint_mean = mol_summary.get('fingerprint_mean', np.zeros(1024))
        fingerprint_max = mol_summary.get('fingerprint_max', np.zeros(1024))
        
        if isinstance(fingerprint_mean, (list, np.ndarray)) and len(fingerprint_mean) > 0:
            fp_stats = [
                np.mean(fingerprint_mean),
                np.max(fingerprint_mean),
                np.std(fingerprint_mean),
                np.sum(np.array(fingerprint_mean) > 0.5),  # 活跃位数
                np.mean(fingerprint_max),
                np.max(fingerprint_max),
                np.sum(np.array(fingerprint_max) > 0.5)
            ]
        else:
            fp_stats = [0.0] * 7
        
        features.extend(fp_stats)
        
        # 确保长度为molecular_feature_dim
        features = features[:self.molecular_feature_dim]
        while len(features) < self.molecular_feature_dim:
            features.append(0.0)
            
        return torch.FloatTensor(features)
    
    def forward(self, herb_ids, molecular_summaries, device):
        """
        Args:
            herb_ids: 中药ID tensor
            molecular_summaries: 预计算的分子摘要字典
            device: 设备
        """
        batch_size = len(herb_ids)
        molecular_embeddings = []
        
        for herb_id in herb_ids:
            herb_id_int = herb_id.item() if torch.is_tensor(herb_id) else int(herb_id)
            
            if herb_id_int in molecular_summaries:
                # 有分子数据的中药
                mol_summary = molecular_summaries[herb_id_int]
                mol_vector = self._summary_to_vector(mol_summary).to(device)
                mol_embedding = self.molecular_encoder(mol_vector)
            else:
                # 缺失分子数据的弱实体
                mol_embedding = self.default_molecular_embedding
            
            molecular_embeddings.append(mol_embedding)
        
        molecular_embeddings = torch.stack(molecular_embeddings)
        
        # 批归一化和激活
        if batch_size > 1:
            molecular_embeddings = self.tanh(self.bn(molecular_embeddings))
        else:
            molecular_embeddings = self.tanh(molecular_embeddings)
            
        return molecular_embeddings


class MultiGraphRecommenderV40(nn.Module):
    """
    V4.0版本：在V3.2.1基础上添加分子摘要视图
    
    核心改进：
    1. 保持V3.2.1的成功架构（自适应视图加权）
    2. 添加第四个视图：分子摘要视图
    3. 扩展herb_view_weights从2参数到4参数
    4. 处理分子数据缺失问题
    """
    def __init__(self, num_symptoms, num_herbs, embedding_dim, gcn_layers=2):
        super(MultiGraphRecommenderV40, self).__init__()

        self.num_symptoms = num_symptoms
        self.num_herbs = num_herbs
        self.embedding_dim = embedding_dim
        self.gcn_layers = gcn_layers
        
        # 嵌入层（与V3.2.1相同）
        self.embedding = nn.Embedding(num_symptoms + num_herbs, embedding_dim)
        
        # === GCN模块定义（与V3.2.1完全相同）===
        self.gcn_sh_1 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.gcn_sh_2 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.linear_sh_1 = nn.Linear(embedding_dim, embedding_dim)
        self.linear_sh_2 = nn.Linear(embedding_dim, embedding_dim)
        self.bn_sh_1 = nn.BatchNorm1d(embedding_dim)
        self.bn_sh_2 = nn.BatchNorm1d(embedding_dim)

        self.gcn_ss_1 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.gcn_ss_2 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.linear_ss_1 = nn.Linear(embedding_dim, embedding_dim)
        self.linear_ss_2 = nn.Linear(embedding_dim, embedding_dim)
        self.bn_ss_1 = nn.BatchNorm1d(embedding_dim)
        self.bn_ss_2 = nn.BatchNorm1d(embedding_dim)

        self.gcn_hh_1 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.gcn_hh_2 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.linear_hh_1 = nn.Linear(embedding_dim, embedding_dim)
        self.linear_hh_2 = nn.Linear(embedding_dim, embedding_dim)
        self.bn_hh_1 = nn.BatchNorm1d(embedding_dim)
        self.bn_hh_2 = nn.BatchNorm1d(embedding_dim)

        # === [V4.0核心改进] 分子摘要视图编码器 ===
        self.molecular_view = MolecularViewEncoder(embedding_dim)
        
        # === [V4.0扩展] 自适应视图加权 ===
        # 症状侧保持不变
        self.symptom_view_weights = nn.Parameter(torch.ones(2))  # [G_sh, G_ss]
        # 中药侧扩展到四个视图
        self.herb_view_weights = nn.Parameter(torch.ones(4))     # [G_sh, G_hh, 分子视图, 传统嵌入]
        
        # 输出层（与V3.2.1相同）
        self.symptom_projection = nn.Linear(embedding_dim, embedding_dim)
        self.herb_projection = nn.Linear(embedding_dim, embedding_dim)
        self.bn_symptom = nn.BatchNorm1d(embedding_dim)
        self.bn_herb = nn.BatchNorm1d(embedding_dim)
        
        # 用户症状聚合层
        self.patient_mlp = nn.Linear(embedding_dim, embedding_dim)
        self.bn_patient = nn.BatchNorm1d(embedding_dim)
        
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        
        # 存储分子摘要数据
        self.molecular_summaries = {}
        
        self._init_weights()
        
    def _init_weights(self):
        nn.init.xavier_uniform_(self.embedding.weight)

    def load_molecular_data(self, molecular_summary_path):
        """加载预处理的分子摘要数据"""
        try:
            with open(molecular_summary_path, 'rb') as f:
                self.molecular_summaries = pickle.load(f)
            print(f"成功加载了 {len(self.molecular_summaries)} 个中药的分子摘要")
            return True
        except Exception as e:
            print(f"加载分子数据失败: {e}")
            self.molecular_summaries = {}
            return False

    def get_view_weights(self):
        """返回当前的视图权重（用于分析）"""
        symptom_weights = torch.softmax(self.symptom_view_weights, dim=0)
        herb_weights = torch.softmax(self.herb_view_weights, dim=0)
        return {
            'symptom': {
                'G_sh': symptom_weights[0].item(),
                'G_ss': symptom_weights[1].item()
            },
            'herb': {
                'G_sh': herb_weights[0].item(),
                'G_hh': herb_weights[1].item(),
                'molecular': herb_weights[2].item(),
                'traditional': herb_weights[3].item()
            },
            'molecular_coverage': len(self.molecular_summaries) / self.num_herbs if self.num_herbs > 0 else 0
        }

    def forward(self, g_sh, g_ss, g_hh, patient_symptoms_batch):
        device = patient_symptoms_batch.device
        
        # === 阶段1: 初始嵌入（与V3.2.1相同）===
        initial_embeds_sh = self.embedding(g_sh.nodes())
        initial_embeds_s = self.embedding(g_ss.nodes())
        initial_embeds_h = self.embedding(g_hh.nodes() + self.num_symptoms)

        # === 阶段2: 三个图的GCN传播（与V3.2.1完全相同）===
        # G_sh传播
        b0_sh = self.gcn_sh_1(g_sh, initial_embeds_sh)
        b1_sh = self.tanh(self.bn_sh_1(self.linear_sh_1(initial_embeds_sh + b0_sh)))
        b1_Nsh = self.gcn_sh_2(g_sh, b1_sh)
        b2_sh = self.tanh(self.bn_sh_2(self.linear_sh_2(b1_sh + b1_Nsh)))

        # G_ss传播
        r0_s = self.gcn_ss_1(g_ss, initial_embeds_s)
        r1_s = self.tanh(self.bn_ss_1(self.linear_ss_1(initial_embeds_s + r0_s)))
        r1_Ns = self.gcn_ss_2(g_ss, r1_s)
        r2_s = self.tanh(self.bn_ss_2(self.linear_ss_2(r1_s + r1_Ns)))

        # G_hh传播
        r0_h = self.gcn_hh_1(g_hh, initial_embeds_h)
        r1_h = self.tanh(self.bn_hh_1(self.linear_hh_1(initial_embeds_h + r0_h)))
        r1_Nh = self.gcn_hh_2(g_hh, r1_h)
        r2_h = self.tanh(self.bn_hh_2(self.linear_hh_2(r1_h + r1_Nh)))

        # === 阶段3: 提取症状和中药的表示（与V3.2.1相同）===
        b2_s = b2_sh[:self.num_symptoms]    # 从G_sh中提取症状表示
        b2_h = b2_sh[self.num_symptoms:]    # 从G_sh中提取中药表示
        
        # === [V4.0新增] 阶段4: 分子摘要视图 ===
        herb_ids = torch.arange(self.num_herbs).to(device)
        m_h = self.molecular_view(herb_ids, self.molecular_summaries, device)
        
        # === [V4.0扩展] 阶段5: 自适应视图融合 ===
        # 计算归一化的视图权重
        symptom_weights = torch.softmax(self.symptom_view_weights, dim=0)
        herb_weights = torch.softmax(self.herb_view_weights, dim=0)
        
        # 症状侧融合：保持V3.2.1不变
        fused_symptom = symptom_weights[0] * b2_s + symptom_weights[1] * r2_s
        
        # 中药侧融合：扩展到四个视图
        fused_herb = (herb_weights[0] * b2_h +           # G_sh中药表示
                     herb_weights[1] * r2_h +            # G_hh表示  
                     herb_weights[2] * m_h +             # 分子摘要表示
                     herb_weights[3] * initial_embeds_h) # 传统嵌入
        
        # 投影和归一化（与V3.2.1相同）
        final_symptom = self.tanh(self.bn_symptom(self.symptom_projection(fused_symptom)))
        final_herb = self.tanh(self.bn_herb(self.herb_projection(fused_herb)))

        # === 阶段6: 患者症状聚合（与V3.2.1相同）===
        patient_symptom_sum = torch.mm(patient_symptoms_batch.float(), final_symptom)
        symptom_count = patient_symptoms_batch.sum(dim=1, keepdim=True)
        symptom_count[symptom_count == 0] = 1  # 避免除零
        patient_representation = patient_symptom_sum / symptom_count
        
        patient_representation = self.relu(
            self.bn_patient(self.patient_mlp(patient_representation))
        )

        # === 阶段7: 计算推荐分数（与V3.2.1相同）===
        recommendation_scores = torch.mm(patient_representation, final_herb.t())

        return recommendation_scores


# === 辅助函数：用于训练时监控视图权重 ===
def log_view_weights(model, epoch):
    """在训练过程中记录视图权重"""
    weights = model.get_view_weights()
    print(f"\n[Epoch {epoch}] V4.0视图权重:")
    print(f"  症状侧 - G_sh: {weights['symptom']['G_sh']:.4f}, G_ss: {weights['symptom']['G_ss']:.4f}")
    print(f"  中药侧 - G_sh: {weights['herb']['G_sh']:.4f}, G_hh: {weights['herb']['G_hh']:.4f}")
    print(f"          分子视图: {weights['herb']['molecular']:.4f}, 传统嵌入: {weights['herb']['traditional']:.4f}")
    print(f"  分子覆盖率: {weights['molecular_coverage']:.1%}")


# === 简单的测试代码 ===
if __name__ == '__main__':
    num_symptoms, num_herbs = 390, 811
    
    # 创建模拟的图对象
    g_sh_demo = dgl.graph(([],[]), num_nodes=num_symptoms+num_herbs)
    g_ss_demo = dgl.graph(([],[]), num_nodes=num_symptoms)
    g_hh_demo = dgl.graph(([],[]), num_nodes=num_herbs)
    g_sh_demo = dgl.add_self_loop(g_sh_demo)
    g_ss_demo = dgl.add_self_loop(g_ss_demo)
    g_hh_demo = dgl.add_self_loop(g_hh_demo)
    
    # 实例化V4.0模型
    model_v4_0 = MultiGraphRecommenderV40(num_symptoms, num_herbs, embedding_dim=128)
    print("=== Model V4.0 (分子摘要视图) 实例化成功 ===\n")
    
    # 显示初始权重
    print("初始视图权重:")
    weights = model_v4_0.get_view_weights()
    print(f"  症状侧 - G_sh: {weights['symptom']['G_sh']:.4f}, G_ss: {weights['symptom']['G_ss']:.4f}")
    print(f"  中药侧 - G_sh: {weights['herb']['G_sh']:.4f}, G_hh: {weights['herb']['G_hh']:.4f}")
    print(f"          分子视图: {weights['herb']['molecular']:.4f}, 传统嵌入: {weights['herb']['traditional']:.4f}")
    
    # 模拟一个批次的输入
    batch_size = 4
    mock_patient_batch = torch.randint(0, 2, (batch_size, num_symptoms)).float()
    
    print(f"\n模拟输入 -> 症状批次形状: {mock_patient_batch.shape}")
    
    # 模拟一次前向传播
    scores = model_v4_0(g_sh_demo, g_ss_demo, g_hh_demo, mock_patient_batch)
    
    print(f"模型前向传播完成，输出推荐分数的形状: {scores.shape}")
    
    # 模拟训练后的权重变化
    print("\n=== V4.0权重解释 ===")
    print("理想情况下，训练后的权重分布可能是:")
    print("症状侧 - G_sh: 0.7000, G_ss: 0.3000 (与V3.2.1类似)")
    print("中药侧 - G_sh: 0.4000, G_hh: 0.3000, 分子视图: 0.2000, 传统嵌入: 0.1000")
    print("\n这说明：")
    print("  - G_sh仍是最重要的视图（提供症状-中药直接关联）")
    print("  - 分子视图权重显示其贡献程度")
    print("  - 如果分子权重>0.15，说明化学信息有显著价值")
    print("  - 传统嵌入作为基础补充")
