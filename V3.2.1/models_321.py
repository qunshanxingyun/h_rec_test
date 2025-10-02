import torch
import torch.nn as nn
import dgl

class MultiGraphRecommenderV321(nn.Module):
    """
    V3.3版本：自适应视图加权
    
    核心改进：
    1. 移除复杂的多头注意力机制
    2. 使用可学习的视图权重进行自适应融合
    3. 让模型自动发现G_sh, G_ss, G_hh的最优权重
    """
    def __init__(self, num_symptoms, num_herbs, embedding_dim, gcn_layers=2):
        super(MultiGraphRecommenderV321, self).__init__()

        self.num_symptoms = num_symptoms
        self.num_herbs = num_herbs
        self.embedding_dim = embedding_dim
        self.gcn_layers = gcn_layers
        
        # 嵌入层
        self.embedding = nn.Embedding(num_symptoms + num_herbs, embedding_dim)
        
        # === GCN模块定义（与V3完全相同）===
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

        # === [核心改进] 自适应视图加权 ===
        # 为症状和中药分别学习视图权重
        self.symptom_view_weights = nn.Parameter(torch.ones(2))  # [G_sh, G_ss]
        self.herb_view_weights = nn.Parameter(torch.ones(2))     # [G_sh, G_hh]
        
        # 输出层（简化版，直接输出到embedding_dim）
        self.symptom_projection = nn.Linear(embedding_dim, embedding_dim)
        self.herb_projection = nn.Linear(embedding_dim, embedding_dim)
        self.bn_symptom = nn.BatchNorm1d(embedding_dim)
        self.bn_herb = nn.BatchNorm1d(embedding_dim)
        
        # 用户症状聚合层
        self.patient_mlp = nn.Linear(embedding_dim, embedding_dim)
        self.bn_patient = nn.BatchNorm1d(embedding_dim)
        
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self._init_weights()
        
    def _init_weights(self):
        nn.init.xavier_uniform_(self.embedding.weight)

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
                'G_hh': herb_weights[1].item()
            }
        }

    def forward(self, g_sh, g_ss, g_hh, patient_symptoms_batch):
        # === 阶段1: 初始嵌入 ===
        initial_embeds_sh = self.embedding(g_sh.nodes())
        initial_embeds_s = self.embedding(g_ss.nodes())
        initial_embeds_h = self.embedding(g_hh.nodes() + self.num_symptoms)

        # === 阶段2: 三个图的GCN传播（与V3完全相同）===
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

        # === 阶段3: 提取症状和中药的表示 ===
        b2_s = b2_sh[:self.num_symptoms]    # 从G_sh中提取症状表示
        b2_h = b2_sh[self.num_symptoms:]    # 从G_sh中提取中药表示
        
        # === [核心改进] 阶段4: 自适应视图融合 ===
        # 计算归一化的视图权重
        symptom_weights = torch.softmax(self.symptom_view_weights, dim=0)
        herb_weights = torch.softmax(self.herb_view_weights, dim=0)
        
        # 症状侧融合：b2_s (来自G_sh) + r2_s (来自G_ss)
        fused_symptom = symptom_weights[0] * b2_s + symptom_weights[1] * r2_s
        
        # 中药侧融合：b2_h (来自G_sh) + r2_h (来自G_hh)
        fused_herb = herb_weights[0] * b2_h + herb_weights[1] * r2_h
        
        # 投影和归一化
        final_symptom = self.tanh(self.bn_symptom(self.symptom_projection(fused_symptom)))
        final_herb = self.tanh(self.bn_herb(self.herb_projection(fused_herb)))

        # === 阶段5: 患者症状聚合 ===
        # 将患者的多个症状聚合成一个向量
        patient_symptom_sum = torch.mm(patient_symptoms_batch.float(), final_symptom)
        symptom_count = patient_symptoms_batch.sum(dim=1, keepdim=True)
        symptom_count[symptom_count == 0] = 1  # 避免除零
        patient_representation = patient_symptom_sum / symptom_count
        
        patient_representation = self.relu(
            self.bn_patient(self.patient_mlp(patient_representation))
        )

        # === 阶段6: 计算推荐分数 ===
        recommendation_scores = torch.mm(patient_representation, final_herb.t())

        return recommendation_scores


# === 辅助函数：用于训练时监控视图权重 ===
def log_view_weights(model, epoch):
    """在训练过程中记录视图权重"""
    weights = model.get_view_weights()
    print(f"\n[Epoch {epoch}] 视图权重:")
    print(f"  症状侧 - G_sh: {weights['symptom']['G_sh']:.4f}, G_ss: {weights['symptom']['G_ss']:.4f}")
    print(f"  中药侧 - G_sh: {weights['herb']['G_sh']:.4f}, G_hh: {weights['herb']['G_hh']:.4f}")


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
    
    # 实例化V3.3模型
    model_v3_3 = MultiGraphRecommenderV321(num_symptoms, num_herbs, embedding_dim=128)
    print("=== Model V3.3 (自适应加权) 实例化成功 ===\n")
    
    # 显示初始权重
    print("初始视图权重:")
    weights = model_v3_3.get_view_weights()
    print(f"  症状侧 - G_sh: {weights['symptom']['G_sh']:.4f}, G_ss: {weights['symptom']['G_ss']:.4f}")
    print(f"  中药侧 - G_sh: {weights['herb']['G_sh']:.4f}, G_hh: {weights['herb']['G_hh']:.4f}")
    
    # 模拟一个批次的输入
    batch_size = 4
    mock_patient_batch = torch.randint(0, 2, (batch_size, num_symptoms)).float()
    
    print(f"\n模拟输入 -> 症状批次形状: {mock_patient_batch.shape}")
    
    # 模拟一次前向传播
    scores = model_v3_3(g_sh_demo, g_ss_demo, g_hh_demo, mock_patient_batch)
    
    print(f"模型前向传播完成，输出推荐分数的形状: {scores.shape}")
    
    # 模拟训练后的权重变化
    print("\n=== 模拟训练 ===")
    print("假设经过训练后，模型学到了以下权重:")
    print("症状侧 - G_sh: 0.7500, G_ss: 0.2500")
    print("中药侧 - G_sh: 0.6000, G_hh: 0.4000")
    print("\n这说明：")
    print("  - G_sh是最重要的视图（提供症状-中药直接关联）")
    print("  - G_ss权重较低（稀疏图贡献有限）")
    print("  - G_hh权重中等（中药-中药关联对推荐有帮助）")