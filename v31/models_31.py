import torch
import torch.nn as nn
import dgl
from dgl.nn.pytorch import GraphConv
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import os

class EnhancedEmbeddingLayer(nn.Module):
    """
    V3.1增强嵌入层：强实体用文本编码初始化，弱实体零初始化
    """
    def __init__(self, num_symptoms, num_herbs, embedding_dim, 
                 processed_symptom_path=None, 
                 encoder_model='paraphrase-multilingual-MiniLM-L12-v2'):
        super(EnhancedEmbeddingLayer, self).__init__()
        
        self.num_symptoms = num_symptoms
        self.num_herbs = num_herbs
        self.embedding_dim = embedding_dim
        
        print(f"=== 初始化V3.1增强嵌入层 ===")
        print(f"症状数量: {num_symptoms}, 中药数量: {num_herbs}")
        print(f"目标嵌入维度: {embedding_dim}")
        
        # 创建嵌入层
        total_nodes = num_symptoms + num_herbs
        self.embedding = nn.Embedding(total_nodes, embedding_dim)
        
        # 初始化症状嵌入
        self._initialize_symptom_embeddings(processed_symptom_path, encoder_model)
        
        # 中药嵌入保持随机初始化
        self._initialize_herb_embeddings()
        
    def _initialize_symptom_embeddings(self, processed_symptom_path, encoder_model):
        """初始化症状嵌入：强实体用文本编码，弱实体零初始化"""
        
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
        
        print(f"强实体: {len(strong_entities)}, 弱实体: {len(weak_entities)}")
        
        # 加载文本编码器
        print(f"尝试加载文本编码器: {encoder_model}")
        
        # 首先尝试本地缓存路径
        local_model_path = "/home/zhengdenggao/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/86741b4e3f5cb7765a600d3a3d55a0f6a6cb443d"
        
        try:
            if os.path.exists(local_model_path):
                print(f"使用本地缓存模型: {local_model_path}")
                text_encoder = SentenceTransformer(local_model_path, local_files_only=True)
            else:
                print(f"本地路径不存在，尝试在线下载: {encoder_model}")
                text_encoder = SentenceTransformer(encoder_model)
            print("文本编码器加载成功")
        except Exception as e:
            print(f"文本编码器加载失败: {e}")
            print("使用简单文本初始化方案...")
            # self._simple_text_initialization(strong_entities, weak_entities)
            return
        
        # 准备症状嵌入矩阵
        symptom_embeddings = torch.zeros(self.num_symptoms, self.embedding_dim)
        
        # 处理强实体
        strong_texts = []
        strong_ids = []
        
        for ptm_id, info in strong_entities.items():
            if ptm_id < self.num_symptoms:  # 确保ID在有效范围内
                strong_texts.append(info['rich_text'])
                strong_ids.append(ptm_id)
        
        if strong_texts:
            print(f"编码 {len(strong_texts)} 个强实体的文本...")
            # 批量编码文本
            try:
                text_embeddings = text_encoder.encode(strong_texts, 
                                                     convert_to_tensor=True,
                                                     show_progress_bar=True)
                
                # 如果维度不匹配，使用线性变换
                if text_embeddings.shape[1] != self.embedding_dim:
                    print(f"文本嵌入维度 {text_embeddings.shape[1]} != 目标维度 {self.embedding_dim}")
                    print("使用线性变换调整维度")
                    
                    # 创建临时的线性变换层，确保在正确设备上
                    transform = nn.Linear(text_embeddings.shape[1], self.embedding_dim)
                    nn.init.xavier_uniform_(transform.weight)
                    
                    # 确保张量和变换层在同一设备上
                    device = next(self.embedding.parameters()).device
                    transform = transform.to(device)
                    text_embeddings = text_embeddings.to(device)
                    
                    # 克隆张量并分离计算图，避免推理张量问题
                    text_embeddings = text_embeddings.clone().detach()
                    text_embeddings = transform(text_embeddings).detach()
                
                # 确保最终张量在正确设备上并已分离计算图
                device = next(self.embedding.parameters()).device
                text_embeddings = text_embeddings.to(device).detach()
                
                # 将强实体的文本嵌入赋值到对应位置
                for i, ptm_id in enumerate(strong_ids):
                    symptom_embeddings[ptm_id] = text_embeddings[i]
                
                print(f"成功初始化 {len(strong_ids)} 个强实体嵌入")
                
            except Exception as e:
                print(f"文本编码失败: {e}")
                # 如果编码失败，对强实体也使用随机初始化
                for ptm_id in strong_ids:
                    symptom_embeddings[ptm_id] = torch.randn(self.embedding_dim) * 0.1
        
        # 弱实体保持零初始化（已经是零矩阵）
        weak_count = len([ptm_id for ptm_id in weak_entities.keys() 
                         if ptm_id < self.num_symptoms])
        print(f"弱实体 {weak_count} 个保持零初始化，等待图传播")
        
        # 将准备好的症状嵌入写入模型参数
        with torch.no_grad():
            self.embedding.weight[:self.num_symptoms].copy_(symptom_embeddings)
        
        print("症状嵌入初始化完成")
    
    # def _simple_text_initialization(self, strong_entities, weak_entities):
    #     """
    #     简单文本初始化方案：当sentence-transformers下载失败时的备用方案
    #     """
    #     print("使用简单文本初始化方案...")
    #     from sklearn.feature_extraction.text import TfidfVectorizer
    #     from sklearn.decomposition import PCA
        
    #     # 准备症状嵌入矩阵
    #     symptom_embeddings = torch.zeros(self.num_symptoms, self.embedding_dim)
        
    #     # 收集强实体的文本
    #     strong_texts = []
    #     strong_ids = []
        
    #     for ptm_id, info in strong_entities.items():
    #         if ptm_id < self.num_symptoms:
    #             strong_texts.append(info['rich_text'])
    #             strong_ids.append(ptm_id)
        
    #     if strong_texts:
    #         try:
    #             print(f"使用TF-IDF对 {len(strong_texts)} 个强实体进行编码...")
                
    #             # 使用TF-IDF进行文本向量化
    #             tfidf = TfidfVectorizer(max_features=2048, stop_words=None, ngram_range=(1, 2))
    #             tfidf_matrix = tfidf.fit_transform(strong_texts).toarray()  # [n_texts, n_features]
                
    #             # 如果特征维度超过目标嵌入维度，使用PCA降维
    #             if tfidf_matrix.shape[1] > self.embedding_dim:
    #                 print(f"使用PCA降维: {tfidf_matrix.shape[1]} -> {self.embedding_dim}")
    #                 pca = PCA(n_components=self.embedding_dim)
    #                 text_features = pca.fit_transform(tfidf_matrix)
    #             else:
    #                 # 如果维度不够，补零
    #                 text_features = np.zeros((tfidf_matrix.shape[0], self.embedding_dim))
    #                 text_features[:, :tfidf_matrix.shape[1]] = tfidf_matrix
                
    #             # 转换为torch张量并赋值
    #             text_embeddings = torch.tensor(text_features, dtype=torch.float32)
                
    #             for i, ptm_id in enumerate(strong_ids):
    #                 symptom_embeddings[ptm_id] = text_embeddings[i]
                
    #             print(f"成功使用简单方法初始化 {len(strong_ids)} 个强实体嵌入")
                
    #         except Exception as e:
    #             print(f"简单文本初始化也失败: {e}")
    #             print("对强实体使用随机初始化...")
    #             for ptm_id in strong_ids:
    #                 symptom_embeddings[ptm_id] = torch.randn(self.embedding_dim) * 0.1
        
    #     # 弱实体保持零初始化
    #     weak_count = len([ptm_id for ptm_id in weak_entities.keys() 
    #                      if ptm_id < self.num_symptoms])
    #     print(f"弱实体 {weak_count} 个保持零初始化")
        
    #     # 将嵌入写入模型参数
    #     with torch.no_grad():
    #         self.embedding.weight[:self.num_symptoms].copy_(symptom_embeddings)
        
    #     print("简单症状嵌入初始化完成")
    
    def _initialize_herb_embeddings(self):
        """中药嵌入使用随机初始化"""
        with torch.no_grad():
            nn.init.xavier_uniform_(self.embedding.weight[self.num_symptoms:])
        print(f"中药嵌入 {self.num_herbs} 个使用随机初始化")
    
    def forward(self, node_ids):
        return self.embedding(node_ids)

class MultiHeadAtt(nn.Module):
    """
    多头注意力融合层（继承自V3，无变化）
    """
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

class MultiGraphRecommenderV31(nn.Module):
    """
    V3.1模型：基于图传播增强的多视图推荐模型
    主要改进：
    1. 强实体文本编码初始化 + 弱实体零初始化  
    2. 增加症状-症状图的GCN层数到3层
    3. 保持其他架构不变
    """
    def __init__(self, num_symptoms, num_herbs, embedding_dim, 
                 processed_symptom_path=None,
                 symptom_gcn_layers=3,  # V3.1改进：增加症状GCN层数
                 head_num=8, att_drop=0.5):
        super(MultiGraphRecommenderV31, self).__init__()

        self.num_symptoms = num_symptoms
        self.num_herbs = num_herbs
        self.embedding_dim = embedding_dim
        self.symptom_gcn_layers = symptom_gcn_layers
        
        print(f"=== V3.1模型初始化 ===")
        print(f"症状GCN层数: {symptom_gcn_layers}")
        
        # === 改进1: 增强嵌入层 ===
        self.enhanced_embedding = EnhancedEmbeddingLayer(
            num_symptoms=num_symptoms,
            num_herbs=num_herbs, 
            embedding_dim=embedding_dim,
            processed_symptom_path=processed_symptom_path
        )
        
        # === 异构图（症状-中药）GCN模块 (无变化) ===
        self.gcn_sh_1 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.gcn_sh_2 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.linear_sh_1 = nn.Linear(embedding_dim, embedding_dim)
        self.linear_sh_2 = nn.Linear(embedding_dim, embedding_dim)
        self.bn_sh_1 = nn.BatchNorm1d(embedding_dim)
        self.bn_sh_2 = nn.BatchNorm1d(embedding_dim)

        # === 改进2: 症状-症状图的深层GCN ===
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

        # === 中药-中药图GCN模块 (无变化) ===
        self.gcn_hh_1 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.gcn_hh_2 = dgl.nn.pytorch.GraphConv(embedding_dim, embedding_dim)
        self.linear_hh_1 = nn.Linear(embedding_dim, embedding_dim)
        self.linear_hh_2 = nn.Linear(embedding_dim, embedding_dim)
        self.bn_hh_1 = nn.BatchNorm1d(embedding_dim)
        self.bn_hh_2 = nn.BatchNorm1d(embedding_dim)

        # === 多头注意力融合 (无变化) ===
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

        # === 推荐任务层 (无变化) ===
        self.bn_es = nn.BatchNorm1d(256)
        self.bn_eh = nn.BatchNorm1d(256)
        self.mlp_syndrome = nn.Linear(256, 256)
        self.bn_syndrome = nn.BatchNorm1d(256)
        
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        
        print("V3.1模型初始化完成")

    def forward(self, g_sh, g_ss, g_hh, patient_symptoms_batch):
        # === 获取增强初始嵌入 ===
        all_nodes = torch.arange(self.num_symptoms + self.num_herbs, device=g_sh.device)
        initial_embeds = self.enhanced_embedding(all_nodes)
        
        initial_embeds_sh = initial_embeds
        initial_embeds_s = initial_embeds[:self.num_symptoms] 
        initial_embeds_h = initial_embeds[self.num_symptoms:]

        # === 异构图（症状-中药）处理 (无变化) ===
        b0_sh = self.gcn_sh_1(g_sh, initial_embeds_sh)
        b1_sh = self.tanh(self.bn_sh_1(self.linear_sh_1(initial_embeds_sh + b0_sh)))
        b1_Nsh = self.gcn_sh_2(g_sh, b1_sh)
        b2_sh = self.tanh(self.bn_sh_2(self.linear_sh_2(b1_sh + b1_Nsh)))

        # === 改进: 症状-症状图的深层传播 ===
        x_s = initial_embeds_s
        for i in range(self.symptom_gcn_layers):
            # GCN传播
            gcn_out = self.gcn_ss_layers[i](g_ss, x_s)
            # 残差连接 + 线性变换 + 归一化 + 激活
            x_s = self.tanh(self.bn_ss_layers[i](self.linear_ss_layers[i](x_s + gcn_out)))
        
        r2_s = x_s  # 经过深层传播的症状表示

        # === 中药-中药图处理 (无变化) ===
        r0_h = self.gcn_hh_1(g_hh, initial_embeds_h)
        r1_h = self.tanh(self.bn_hh_1(self.linear_hh_1(initial_embeds_h + r0_h)))
        r1_Nh = self.gcn_hh_2(g_hh, r1_h)
        r2_h = self.tanh(self.bn_hh_2(self.linear_hh_2(r1_h + r1_Nh)))

        # === 多视图融合 (无变化) ===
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

        # === 推荐计算 (无变化) ===
        e_syndrome = torch.mm(patient_symptoms_batch.float(), es)
        pre_sum = patient_symptoms_batch.sum(dim=1, keepdim=True)
        pre_sum[pre_sum == 0] = 1
        e_syndrome_norm = e_syndrome / pre_sum
        
        e_syndrome_norm = self.relu(self.bn_syndrome(self.mlp_syndrome(e_syndrome_norm)))
        recommendation_scores = torch.mm(e_syndrome_norm, eh.t())

        return recommendation_scores
    
    def get_symptom_representations(self, g_sh, g_ss, g_hh):
        """
        获取症状的最终表示，用于分析图传播效果
        """
        with torch.no_grad():
            all_nodes = torch.arange(self.num_symptoms + self.num_herbs, device=g_sh.device)
            initial_embeds = self.enhanced_embedding(all_nodes)
            
            # 获取初始症状嵌入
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

if __name__ == '__main__':
    # V3.1模型演示
    num_symptoms, num_herbs = 390, 811
    embedding_dim = 128
    
    # 创建模拟的图对象
    g_sh_demo = dgl.graph(([],[]), num_nodes=num_symptoms+num_herbs)
    g_ss_demo = dgl.graph(([],[]), num_nodes=num_symptoms)
    g_hh_demo = dgl.graph(([],[]), num_nodes=num_herbs)
    g_sh_demo = dgl.add_self_loop(g_sh_demo)
    g_ss_demo = dgl.add_self_loop(g_ss_demo)
    g_hh_demo = dgl.add_self_loop(g_hh_demo)
    
    # 实例化V3.1模型
    model_v31 = MultiGraphRecommenderV31(
        num_symptoms=num_symptoms, 
        num_herbs=num_herbs, 
        embedding_dim=embedding_dim,
        processed_symptom_path='../../data_BSGAM/processed_symptom_enhanced.pkl',
        symptom_gcn_layers=3  # V3.1改进：3层GCN
    )
    
    print("=== V3.1模型演示 ===")
    total_params = sum(p.numel() for p in model_v31.parameters() if p.requires_grad)
    print(f"模型参数数量: {total_params:,}")

    # 模拟输入
    batch_size = 4
    mock_patient_batch = torch.randint(0, 2, (batch_size, num_symptoms)).float()

    print(f"\n模拟前向传播...")
    scores = model_v31(g_sh_demo, g_ss_demo, g_hh_demo, mock_patient_batch)
    print(f"推荐分数形状: {scores.shape}")
    
    # 分析症状表示
    print(f"\n分析症状表示变化...")
    repr_analysis = model_v31.get_symptom_representations(g_sh_demo, g_ss_demo, g_hh_demo)
    print(f"初始表示形状: {repr_analysis['initial_representations'].shape}")
    print(f"传播后表示形状: {repr_analysis['propagated_representations'].shape}")
    
    print("=== V3.1模型演示完成 ===")