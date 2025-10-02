"""
V3.6模型实现
中药侧：性味归经特征初始化
症状侧：随机初始化
融合机制：自适应视图加权
"""
import torch
import torch.nn as nn
import dgl
import pickle
import os
import numpy as np


class HerbPropertyEmbeddingV36(nn.Module):
    """
    V3.6中药嵌入层：使用性味归经特征初始化
    """
    def __init__(self, num_herbs, embedding_dim, 
                 processed_herb_path=None):
        super(HerbPropertyEmbeddingV36, self).__init__()
        
        self.num_herbs = num_herbs
        self.embedding_dim = embedding_dim
        
        print(f"=== 初始化V3.6中药嵌入层 ===")
        print(f"中药数量: {num_herbs}")
        print(f"目标嵌入维度: {embedding_dim}")
        
        # 创建嵌入层
        self.embedding = nn.Embedding(num_herbs, embedding_dim)
        
        # 初始化中药嵌入
        self._initialize_herb_embeddings_v36(processed_herb_path)
    
    def _initialize_herb_embeddings_v36(self, processed_herb_path):
        """V3.6核心：使用性味归经特征初始化"""
        
        if processed_herb_path is None or not os.path.exists(processed_herb_path):
            print("警告: 未找到V3.6中药数据，使用随机初始化")
            nn.init.xavier_uniform_(self.embedding.weight)
            return
        
        print(f"加载V3.6中药数据: {processed_herb_path}")
        try:
            with open(processed_herb_path, 'rb') as f:
                herb_data = pickle.load(f)
        except Exception as e:
            print(f"加载失败: {e}, 使用随机初始化")
            nn.init.xavier_uniform_(self.embedding.weight)
            return
        
        herb_feature_vectors = herb_data['herb_feature_vectors']
        feature_dim = herb_data['metadata']['feature_dim']
        
        print(f"性味归经特征维度: {feature_dim}")
        print(f"  性维度: {herb_data['metadata']['property_dim']}")
        print(f"  味维度: {herb_data['metadata']['flavor_dim']}")
        print(f"  归经维度: {herb_data['metadata']['channel_dim']}")
        
        # 统计有特征的中药数量
        feature_matrix = []
        valid_count = 0
        zero_count = 0
        
        for herb_id in range(self.num_herbs):
            if herb_id in herb_feature_vectors:
                feature_vec = herb_feature_vectors[herb_id]
                feature_matrix.append(feature_vec)
                if sum(feature_vec) > 0:
                    valid_count += 1
                else:
                    zero_count += 1
            else:
                # 缺失数据，用全零
                feature_matrix.append([0] * feature_dim)
                zero_count += 1
        
        feature_matrix = torch.FloatTensor(feature_matrix)
        
        print(f"\n特征覆盖情况:")
        print(f"  有非零特征: {valid_count}/{self.num_herbs}")
        print(f"  全零特征: {zero_count}/{self.num_herbs}")
        
        # === 创建特征映射层 ===
        print(f"\n=== 特征映射: {feature_dim} -> {self.embedding_dim} ===")
        
        self.feature_mapper = nn.Linear(feature_dim, self.embedding_dim)
        nn.init.xavier_uniform_(self.feature_mapper.weight)
        
        device = next(self.embedding.parameters()).device
        self.feature_mapper = self.feature_mapper.to(device)
        feature_matrix = feature_matrix.to(device)
        
        # 映射特征向量到嵌入空间
        with torch.no_grad():
            herb_embeddings = self.feature_mapper(feature_matrix)
            
            # 对于全零特征的中药，用随机初始化
            zero_mask = (feature_matrix.sum(dim=1) == 0)
            random_embeds = torch.randn(zero_mask.sum(), self.embedding_dim).to(device)
            nn.init.xavier_uniform_(random_embeds)
            
            herb_embeddings[zero_mask] = random_embeds
            
            # 写入embedding层
            self.embedding.weight.copy_(herb_embeddings)
        
        print(f"成功初始化 {valid_count} 个中药（基于性味归经）")
        print(f"随机初始化 {zero_count} 个中药（无特征数据）")
        
        # 统计信息
        print(f"\n嵌入统计:")
        print(f"  平均范数: {herb_embeddings.norm(dim=1).mean().item():.4f}")
        print(f"  最小范数: {herb_embeddings.norm(dim=1).min().item():.4f}")
        print(f"  最大范数: {herb_embeddings.norm(dim=1).max().item():.4f}")
        
        print("V3.6中药嵌入初始化完成")
    
    def forward(self, herb_ids):
        return self.embedding(herb_ids)


class MultiGraphRecommenderV36(nn.Module):
    """
    V3.6模型：中药性味归经特征 + 自适应视图加权
    
    改进点：
    1. 中药侧：性味归经特征初始化
    2. 症状侧：随机初始化（数据驱动）
    3. 融合机制：自适应加权（V3.2.1验证有效）
    """
    def __init__(self, num_symptoms, num_herbs, embedding_dim,
                 processed_herb_path=None,
                 symptom_gcn_layers=3):
        super(MultiGraphRecommenderV36, self).__init__()
        
        self.num_symptoms = num_symptoms
        self.num_herbs = num_herbs
        self.embedding_dim = embedding_dim
        self.symptom_gcn_layers = symptom_gcn_layers
        
        print(f"=== V3.6模型初始化 ===")
        print(f"症状GCN层数: {symptom_gcn_layers}")
        print(f"融合机制: 自适应视图加权")
        
        # === 嵌入层 ===
        # 症状：随机初始化（数据驱动）
        self.symptom_embedding = nn.Embedding(num_symptoms, embedding_dim)
        nn.init.xavier_uniform_(self.symptom_embedding.weight)
        print(f"症状嵌入: 随机初始化（数据驱动）")
        
        # 中药：性味归经特征初始化（V3.6核心）
        self.herb_embedding = HerbPropertyEmbeddingV36(
            num_herbs=num_herbs,
            embedding_dim=embedding_dim,
            processed_herb_path=processed_herb_path
        )
        
        # === GCN模块 ===
        # 异构图（症状-中药）
        self.gcn_sh_1 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.gcn_sh_2 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.linear_sh_1 = nn.Linear(embedding_dim, embedding_dim)
        self.linear_sh_2 = nn.Linear(embedding_dim, embedding_dim)
        self.bn_sh_1 = nn.BatchNorm1d(embedding_dim)
        self.bn_sh_2 = nn.BatchNorm1d(embedding_dim)
        
        # 症状-症状图（深层GCN）
        self.gcn_ss_layers = nn.ModuleList([
            dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
            for _ in range(symptom_gcn_layers)
        ])
        self.linear_ss_layers = nn.ModuleList([
            nn.Linear(embedding_dim, embedding_dim)
            for _ in range(symptom_gcn_layers)
        ])
        self.bn_ss_layers = nn.ModuleList([
            nn.BatchNorm1d(embedding_dim)
            for _ in range(symptom_gcn_layers)
        ])
        
        # 中药-中药图
        self.gcn_hh_1 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.gcn_hh_2 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.linear_hh_1 = nn.Linear(embedding_dim, embedding_dim)
        self.linear_hh_2 = nn.Linear(embedding_dim, embedding_dim)
        self.bn_hh_1 = nn.BatchNorm1d(embedding_dim)
        self.bn_hh_2 = nn.BatchNorm1d(embedding_dim)
        
        # === 自适应视图加权（V3.2.1验证有效）===
        self.symptom_view_weights = nn.Parameter(torch.ones(2))  # [G_sh, G_ss]
        self.herb_view_weights = nn.Parameter(torch.ones(2))     # [G_sh, G_hh]
        
        # 投影层
        self.symptom_projection = nn.Linear(embedding_dim, embedding_dim)
        self.herb_projection = nn.Linear(embedding_dim, embedding_dim)
        self.bn_symptom = nn.BatchNorm1d(embedding_dim)
        self.bn_herb = nn.BatchNorm1d(embedding_dim)
        
        # 用户症状聚合
        self.patient_mlp = nn.Linear(embedding_dim, embedding_dim)
        self.bn_patient = nn.BatchNorm1d(embedding_dim)
        
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        
        print("V3.6模型初始化完成")
    
    def get_view_weights(self):
        """获取当前视图权重（用于监控）"""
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
        # === 阶段1: 获取初始嵌入 ===
        symptom_nodes = torch.arange(self.num_symptoms, device=g_sh.device)
        herb_nodes = torch.arange(self.num_herbs, device=g_sh.device)
        
        initial_embeds_s = self.symptom_embedding(symptom_nodes)
        initial_embeds_h = self.herb_embedding(herb_nodes)
        
        # 拼接为异构图的完整嵌入
        initial_embeds_sh = torch.cat([initial_embeds_s, initial_embeds_h], dim=0)
        
        # === 阶段2: 三个图的GCN传播 ===
        # G_sh传播
        b0_sh = self.gcn_sh_1(g_sh, initial_embeds_sh)
        b1_sh = self.tanh(self.bn_sh_1(self.linear_sh_1(initial_embeds_sh + b0_sh)))
        b1_Nsh = self.gcn_sh_2(g_sh, b1_sh)
        b2_sh = self.tanh(self.bn_sh_2(self.linear_sh_2(b1_sh + b1_Nsh)))
        
        # G_ss传播（深层）
        x_s = initial_embeds_s
        for i in range(self.symptom_gcn_layers):
            gcn_out = self.gcn_ss_layers[i](g_ss, x_s)
            x_s = self.tanh(self.bn_ss_layers[i](self.linear_ss_layers[i](x_s + gcn_out)))
        r2_s = x_s
        
        # G_hh传播
        r0_h = self.gcn_hh_1(g_hh, initial_embeds_h)
        r1_h = self.tanh(self.bn_hh_1(self.linear_hh_1(initial_embeds_h + r0_h)))
        r1_Nh = self.gcn_hh_2(g_hh, r1_h)
        r2_h = self.tanh(self.bn_hh_2(self.linear_hh_2(r1_h + r1_Nh)))
        
        # === 阶段3: 提取症状和中药表示 ===
        b2_s = b2_sh[:self.num_symptoms]
        b2_h = b2_sh[self.num_symptoms:]
        
        # === 阶段4: 自适应视图加权融合 ===
        symptom_weights = torch.softmax(self.symptom_view_weights, dim=0)
        herb_weights = torch.softmax(self.herb_view_weights, dim=0)
        
        fused_symptom = symptom_weights[0] * b2_s + symptom_weights[1] * r2_s
        fused_herb = herb_weights[0] * b2_h + herb_weights[1] * r2_h
        
        final_symptom = self.tanh(self.bn_symptom(self.symptom_projection(fused_symptom)))
        final_herb = self.tanh(self.bn_herb(self.herb_projection(fused_herb)))
        
        # === 阶段5: 患者症状聚合 ===
        patient_symptom_sum = torch.mm(patient_symptoms_batch.float(), final_symptom)
        symptom_count = patient_symptoms_batch.sum(dim=1, keepdim=True)
        symptom_count[symptom_count == 0] = 1
        patient_representation = patient_symptom_sum / symptom_count
        
        patient_representation = self.relu(
            self.bn_patient(self.patient_mlp(patient_representation))
        )
        
        # === 阶段6: 推荐分数 ===
        recommendation_scores = torch.mm(patient_representation, final_herb.t())
        
        return recommendation_scores


if __name__ == '__main__':
    # V3.6模型演示
    num_symptoms, num_herbs = 390, 811
    embedding_dim = 128
    
    # 创建模拟图
    g_sh_demo = dgl.graph(([],[]), num_nodes=num_symptoms+num_herbs)
    g_ss_demo = dgl.graph(([],[]), num_nodes=num_symptoms)
    g_hh_demo = dgl.graph(([],[]), num_nodes=num_herbs)
    g_sh_demo = dgl.add_self_loop(g_sh_demo)
    g_ss_demo = dgl.add_self_loop(g_ss_demo)
    g_hh_demo = dgl.add_self_loop(g_hh_demo)
    
    # 实例化V3.6模型
    print("\n" + "=" * 60)
    model_v36 = MultiGraphRecommenderV36(
        num_symptoms=num_symptoms,
        num_herbs=num_herbs,
        embedding_dim=embedding_dim,
        processed_herb_path='../../data_BSGAM/processed_herb_properties_v36.pkl',
        symptom_gcn_layers=3
    )
    print("=" * 60)
    
    # 显示初始权重
    print("\n初始视图权重:")
    weights = model_v36.get_view_weights()
    print(f"  症状侧 - G_sh: {weights['symptom']['G_sh']:.4f}, G_ss: {weights['symptom']['G_ss']:.4f}")
    print(f"  中药侧 - G_sh: {weights['herb']['G_sh']:.4f}, G_hh: {weights['herb']['G_hh']:.4f}")
    
    # 参数统计
    total_params = sum(p.numel() for p in model_v36.parameters() if p.requires_grad)
    print(f"\n模型参数数量: {total_params:,}")
    
    # 模拟前向传播
    batch_size = 4
    mock_patient_batch = torch.randint(0, 2, (batch_size, num_symptoms)).float()
    
    print(f"\n模拟前向传播...")
    scores = model_v36(g_sh_demo, g_ss_demo, g_hh_demo, mock_patient_batch)
    print(f"推荐分数形状: {scores.shape}")
    print(f"\nV3.6模型演示完成")