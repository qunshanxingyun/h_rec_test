import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from dgl.nn.pytorch import GraphConv
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import os

class EnhancedEmbeddingLayerV32(nn.Module):
    """
    V3.2增强嵌入层：流形对齐初始化
    主要改进：弱实体初始化在强实体定义的语义流形上，而非零初始化
    """
    def __init__(self, num_symptoms, num_herbs, embedding_dim, 
                 processed_symptom_path=None, 
                 encoder_model='paraphrase-multilingual-MiniLM-L12-v2'):
        super(EnhancedEmbeddingLayerV32, self).__init__()
        
        self.num_symptoms = num_symptoms
        self.num_herbs = num_herbs
        self.embedding_dim = embedding_dim
        
        print(f"=== 初始化V3.2增强嵌入层 ===")
        print(f"症状数量: {num_symptoms}, 中药数量: {num_herbs}")
        print(f"目标嵌入维度: {embedding_dim}")
        
        # 创建嵌入层
        total_nodes = num_symptoms + num_herbs
        self.embedding = nn.Embedding(total_nodes, embedding_dim)
        
        # 初始化症状嵌入（V3.2核心改进）
        self._initialize_symptom_embeddings_v32(processed_symptom_path, encoder_model)
        
        # 中药嵌入保持随机初始化
        self._initialize_herb_embeddings()
        
    def _initialize_symptom_embeddings_v32(self, processed_symptom_path, encoder_model):
        """V3.2改进：使用流形对齐初始化"""
        
        if processed_symptom_path is None or not os.path.exists(processed_symptom_path):
            print("警告: 未找到症状增强数据，使用随机初始化")
            nn.init.xavier_uniform_(self.embedding.weight[:self.num_symptoms])
            return
        
        print(f"加载症状增强数据: {processed_symptom_path}")
        try:
            with open(processed_symptom_path, 'rb') as f:
                symptom_data = pickle.load(f)
        except Exception as e:
            print(f"加载失败: {e}, 使用随机初始化")
            nn.init.xavier_uniform_(self.embedding.weight[:self.num_symptoms])
            return
            
        strong_entities = symptom_data['strong_entities']
        weak_entities = symptom_data['weak_entities']
        all_symptom_names = symptom_data.get('all_symptom_names', {})  # 假设包含所有症状名称
        
        print(f"强实体: {len(strong_entities)}, 弱实体: {len(weak_entities)}")
        
        # 加载文本编码器
        print(f"加载文本编码器: {encoder_model}")
        local_model_path = "/home/zhengdenggao/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/86741b4e3f5cb7765a600d3a3d55a0f6a6cb443d"
        
        try:
            if os.path.exists(local_model_path):
                text_encoder = SentenceTransformer(local_model_path, local_files_only=True)
            else:
                text_encoder = SentenceTransformer(encoder_model)
            print("文本编码器加载成功")
        except Exception as e:
            print(f"文本编码器加载失败: {e}")
            nn.init.xavier_uniform_(self.embedding.weight[:self.num_symptoms])
            return
        
        # 准备症状嵌入矩阵
        symptom_embeddings = torch.zeros(self.num_symptoms, self.embedding_dim)
        
        # === 第一步：处理强实体 ===
        strong_texts = []
        strong_ids = []
        
        for ptm_id, info in strong_entities.items():
            if ptm_id < self.num_symptoms:
                strong_texts.append(info['rich_text'])
                strong_ids.append(ptm_id)
        
        if strong_texts:
            print(f"编码 {len(strong_texts)} 个强实体的文本...")
            try:
                strong_text_embeddings = text_encoder.encode(strong_texts, 
                                                            convert_to_tensor=True,
                                                            show_progress_bar=True)
                
                # 转换维度
                if strong_text_embeddings.shape[1] != self.embedding_dim:
                    transform = nn.Linear(strong_text_embeddings.shape[1], self.embedding_dim)
                    nn.init.xavier_uniform_(transform.weight)
                    device = next(self.embedding.parameters()).device
                    transform = transform.to(device)
                    strong_text_embeddings = strong_text_embeddings.to(device)
                    strong_text_embeddings = transform(strong_text_embeddings).detach()
                
                device = next(self.embedding.parameters()).device
                strong_text_embeddings = strong_text_embeddings.to(device).detach()
                
                # 赋值强实体嵌入
                for i, ptm_id in enumerate(strong_ids):
                    symptom_embeddings[ptm_id] = strong_text_embeddings[i]
                
                print(f"成功初始化 {len(strong_ids)} 个强实体嵌入")
                
                # === V3.2核心改进：流形对齐初始化弱实体 ===
                if len(weak_entities) > 0:
                    print("\n=== V3.2流形对齐初始化弱实体 ===")
                    
                    # 计算强实体嵌入的统计特性
                    strong_mean = strong_text_embeddings.mean(dim=0)
                    strong_std = strong_text_embeddings.std(dim=0) + 1e-6  # 避免除零
                    
                    # 收集弱实体名称
                    weak_texts = []
                    weak_ids = []
                    
                    for ptm_id in weak_entities.keys():
                        if ptm_id < self.num_symptoms:
                            # 使用症状名称作为文本
                            symptom_name = all_symptom_names.get(ptm_id, f"症状{ptm_id}")
                            weak_texts.append(symptom_name)
                            weak_ids.append(ptm_id)
                    
                    if weak_texts:
                        print(f"编码 {len(weak_texts)} 个弱实体名称...")
                        weak_name_embeddings = text_encoder.encode(weak_texts,
                                                                  convert_to_tensor=True,
                                                                  show_progress_bar=True)
                        
                        # 维度转换
                        if weak_name_embeddings.shape[1] != self.embedding_dim:
                            weak_name_embeddings = weak_name_embeddings.to(device)
                            weak_name_embeddings = transform(weak_name_embeddings).detach()
                        
                        # 流形对齐：将弱实体投影到强实体的分布上
                        weak_mean = weak_name_embeddings.mean(dim=0)
                        weak_std = weak_name_embeddings.std(dim=0) + 1e-6
                        
                        # 标准化并重新缩放到强实体的分布
                        aligned_weak_embeddings = (weak_name_embeddings - weak_mean) / weak_std * strong_std + strong_mean
                        
                        # 赋值弱实体嵌入
                        for i, ptm_id in enumerate(weak_ids):
                            symptom_embeddings[ptm_id] = aligned_weak_embeddings[i]
                        
                        print(f"成功使用流形对齐初始化 {len(weak_ids)} 个弱实体")
                        
                        # 统计信息
                        print(f"强实体嵌入均值范数: {strong_mean.norm().item():.4f}")
                        print(f"弱实体对齐后均值范数: {aligned_weak_embeddings.mean(0).norm().item():.4f}")
                    
            except Exception as e:
                print(f"嵌入初始化失败: {e}")
                nn.init.xavier_uniform_(self.embedding.weight[:self.num_symptoms])
                return
        
        # 将准备好的症状嵌入写入模型参数
        with torch.no_grad():
            self.embedding.weight[:self.num_symptoms].copy_(symptom_embeddings)
        
        print("V3.2症状嵌入初始化完成")
    
    def _initialize_herb_embeddings(self):
        """中药嵌入使用随机初始化"""
        with torch.no_grad():
            nn.init.xavier_uniform_(self.embedding.weight[self.num_symptoms:])
        print(f"中药嵌入 {self.num_herbs} 个使用随机初始化")
    
    def forward(self, node_ids):
        return self.embedding(node_ids)
    
    def get_symptom_embeddings(self):
        """获取所有症状的嵌入，用于计算传播对比损失"""
        return self.embedding.weight[:self.num_symptoms].detach()

# MultiHeadAtt类保持不变
class MultiHeadAtt(nn.Module):
    """多头注意力融合层（继承自V3，无变化）"""
    def __init__(self, query_dim, key_dim, attention_dim, head_num, dropout, output_size=256):
        super(MultiHeadAtt, self).__init__()
        assert attention_dim % head_num == 0
        
        self.attention_dim = attention_dim
        self.head_num = head_num
        self.head_dim = self.attention_dim // self.head_num

        self.W_Q = nn.Linear(query_dim, self.attention_dim)
        self.W_K = nn.Linear(key_dim, self.attention_dim)
        self.W_V = nn.Linear(key_dim, self.attention_dim)

        self.fc = nn.Linear(self.attention_dim, output_size)
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([self.head_dim]))

    def forward(self, query, key, value):
        batch_size = query.shape[0]
        device = query.device
        
        Q = self.W_Q(query)
        K = self.W_K(key)
        V = self.W_V(value)

        Q = Q.view(batch_size, -1, self.head_num, self.head_dim).permute(0, 2, 1, 3)
        K = K.view(batch_size, -1, self.head_num, self.head_dim).permute(0, 2, 1, 3)
        V = V.view(batch_size, -1, self.head_num, self.head_dim).permute(0, 2, 1, 3)

        energy = torch.matmul(Q, K.permute(0, 1, 3, 2)) / self.scale.to(device)
        attention = torch.softmax(energy, dim=-1)

        x = torch.matmul(self.dropout(attention), V)
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(batch_size, -1, self.attention_dim)
        x = self.fc(x)
        return x

class MultiGraphRecommenderV32(nn.Module):
    """
    V3.2模型：基于流形对齐和对比学习的多视图推荐模型
    主要改进：
    1. 流形对齐的弱实体初始化
    2. 支持传播对比损失
    """
    def __init__(self, num_symptoms, num_herbs, embedding_dim, 
                 processed_symptom_path=None,
                 symptom_gcn_layers=3,
                 head_num=8, att_drop=0.5):
        super(MultiGraphRecommenderV32, self).__init__()

        self.num_symptoms = num_symptoms
        self.num_herbs = num_herbs
        self.embedding_dim = embedding_dim
        self.symptom_gcn_layers = symptom_gcn_layers
        
        print(f"=== V3.2模型初始化 ===")
        print(f"症状GCN层数: {symptom_gcn_layers}")
        
        # === V3.2改进: 使用新的增强嵌入层 ===
        self.enhanced_embedding = EnhancedEmbeddingLayerV32(
            num_symptoms=num_symptoms,
            num_herbs=num_herbs, 
            embedding_dim=embedding_dim,
            processed_symptom_path=processed_symptom_path
        )
        
        # === 以下架构与V3.1相同 ===
        # 异构图（症状-中药）GCN模块
        self.gcn_sh_1 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.gcn_sh_2 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.linear_sh_1 = nn.Linear(embedding_dim, embedding_dim)
        self.linear_sh_2 = nn.Linear(embedding_dim, embedding_dim)
        self.bn_sh_1 = nn.BatchNorm1d(embedding_dim)
        self.bn_sh_2 = nn.BatchNorm1d(embedding_dim)

        # 症状-症状图的深层GCN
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

        # 中药-中药图GCN模块
        self.gcn_hh_1 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.gcn_hh_2 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.linear_hh_1 = nn.Linear(embedding_dim, embedding_dim)
        self.linear_hh_2 = nn.Linear(embedding_dim, embedding_dim)
        self.bn_hh_1 = nn.BatchNorm1d(embedding_dim)
        self.bn_hh_2 = nn.BatchNorm1d(embedding_dim)

        # 多头注意力融合
        attention_inner_dim = embedding_dim * 2 
        self.attention_s = MultiHeadAtt(
            query_dim=embedding_dim,        
            key_dim=embedding_dim,          
            attention_dim=attention_inner_dim, 
            head_num=head_num,
            dropout=att_drop,
            output_size=256
        )
        self.attention_h = MultiHeadAtt(
            query_dim=embedding_dim,
            key_dim=embedding_dim,
            attention_dim=attention_inner_dim,
            head_num=head_num,
            dropout=att_drop,
            output_size=256
        )

        # 推荐任务层
        self.bn_es = nn.BatchNorm1d(256)
        self.bn_eh = nn.BatchNorm1d(256)
        self.mlp_syndrome = nn.Linear(256, 256)
        self.bn_syndrome = nn.BatchNorm1d(256)
        
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        
        print("V3.2模型初始化完成")

    def forward(self, g_sh, g_ss, g_hh, patient_symptoms_batch):
        # 获取增强初始嵌入
        all_nodes = torch.arange(self.num_symptoms + self.num_herbs, device=g_sh.device)
        initial_embeds = self.enhanced_embedding(all_nodes)
        
        initial_embeds_sh = initial_embeds
        initial_embeds_s = initial_embeds[:self.num_symptoms] 
        initial_embeds_h = initial_embeds[self.num_symptoms:]

        # 异构图（症状-中药）处理
        b0_sh = self.gcn_sh_1(g_sh, initial_embeds_sh)
        b1_sh = self.tanh(self.bn_sh_1(self.linear_sh_1(initial_embeds_sh + b0_sh)))
        b1_Nsh = self.gcn_sh_2(g_sh, b1_sh)
        b2_sh = self.tanh(self.bn_sh_2(self.linear_sh_2(b1_sh + b1_Nsh)))

        # 症状-症状图的深层传播
        x_s = initial_embeds_s
        for i in range(self.symptom_gcn_layers):
            gcn_out = self.gcn_ss_layers[i](g_ss, x_s)
            x_s = self.tanh(self.bn_ss_layers[i](self.linear_ss_layers[i](x_s + gcn_out)))
        
        r2_s = x_s

        # 中药-中药图处理
        r0_h = self.gcn_hh_1(g_hh, initial_embeds_h)
        r1_h = self.tanh(self.bn_hh_1(self.linear_hh_1(initial_embeds_h + r0_h)))
        r1_Nh = self.gcn_hh_2(g_hh, r1_h)
        r2_h = self.tanh(self.bn_hh_2(self.linear_hh_2(r1_h + r1_Nh)))

        # 多视图融合
        b2_s = b2_sh[:self.num_symptoms]
        b2_h = b2_sh[self.num_symptoms:]
        
        query_s = (b2_s + r2_s).unsqueeze(1)
        key_s_sources = torch.stack([b2_s, r2_s], dim=1) 
        value_s_sources = key_s_sources
        
        query_h = (b2_h + r2_h).unsqueeze(1)
        key_h_sources = torch.stack([b2_h, r2_h], dim=1) 
        value_h_sources = key_h_sources
        
        es = self.attention_s(query_s, key_s_sources, value_s_sources).squeeze(1)
        eh = self.attention_h(query_h, key_h_sources, value_h_sources).squeeze(1)

        es = self.tanh(self.bn_es(es))
        eh = self.tanh(self.bn_eh(eh))

        # 推荐计算
        e_syndrome = torch.mm(patient_symptoms_batch.float(), es)
        pre_sum = patient_symptoms_batch.sum(dim=1, keepdim=True)
        pre_sum[pre_sum == 0] = 1
        e_syndrome_norm = e_syndrome / pre_sum
        
        e_syndrome_norm = self.relu(self.bn_syndrome(self.mlp_syndrome(e_syndrome_norm)))
        recommendation_scores = torch.mm(e_syndrome_norm, eh.t())

        return recommendation_scores
    
    def get_symptom_representations(self, g_sh, g_ss, g_hh):
        """获取症状的初始和传播后表示，用于分析和对比损失"""
        with torch.no_grad():
            all_nodes = torch.arange(self.num_symptoms + self.num_herbs, device=g_sh.device)
            initial_embeds = self.enhanced_embedding(all_nodes)
            
            initial_embeds_s = initial_embeds[:self.num_symptoms]
            
            # 经过症状-症状图传播后的嵌入
            x_s = initial_embeds_s
            for i in range(self.symptom_gcn_layers):
                gcn_out = self.gcn_ss_layers[i](g_ss, x_s)
                x_s = self.tanh(self.bn_ss_layers[i](self.linear_ss_layers[i](x_s + gcn_out)))
            
            return {
                'initial_representations': initial_embeds_s.cpu(),
                'propagated_representations': x_s.cpu()
            }
    
    def get_symptom_propagated_features(self, g_ss):
        """V3.2新增：获取传播后的症状特征，用于计算对比损失"""
        # 获取初始嵌入
        symptom_nodes = torch.arange(self.num_symptoms, device=g_ss.device)
        initial_embeds_s = self.enhanced_embedding(symptom_nodes)
        
        # 经过症状-症状图传播
        x_s = initial_embeds_s
        for i in range(self.symptom_gcn_layers):
            gcn_out = self.gcn_ss_layers[i](g_ss, x_s)
            x_s = self.tanh(self.bn_ss_layers[i](self.linear_ss_layers[i](x_s + gcn_out)))
        
        return x_s


if __name__ == '__main__':
    # V3.2模型演示
    num_symptoms, num_herbs = 390, 811
    embedding_dim = 128
    
    # 创建模拟的图对象
    g_sh_demo = dgl.graph(([],[]), num_nodes=num_symptoms+num_herbs)
    g_ss_demo = dgl.graph(([],[]), num_nodes=num_symptoms)
    g_hh_demo = dgl.graph(([],[]), num_nodes=num_herbs)
    g_sh_demo = dgl.add_self_loop(g_sh_demo)
    g_ss_demo = dgl.add_self_loop(g_ss_demo)
    g_hh_demo = dgl.add_self_loop(g_hh_demo)
    
    # 实例化V3.2模型
    model_v32 = MultiGraphRecommenderV32(
        num_symptoms=num_symptoms, 
        num_herbs=num_herbs, 
        embedding_dim=embedding_dim,
        processed_symptom_path='../../data_BSGAM/processed_symptom_enhanced.pkl',
        symptom_gcn_layers=3
    )
    
    print("\n=== V3.2模型演示 ===")
    total_params = sum(p.numel() for p in model_v32.parameters() if p.requires_grad)
    print(f"模型参数数量: {total_params:,}")

    # 模拟输入
    batch_size = 4
    mock_patient_batch = torch.randint(0, 2, (batch_size, num_symptoms)).float()

    print(f"\n模拟前向传播...")
    scores = model_v32(g_sh_demo, g_ss_demo, g_hh_demo, mock_patient_batch)
    print(f"推荐分数形状: {scores.shape}")