#基于sentence_transformers导入Qwen3-Embedding-8B模型
# 记得设置export CUDA_VISIBLE_DEVICES=0
# 否则会报RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cuda:1!
import torch
from sentence_transformers import SentenceTransformer
import pickle
import os

# 不再需要设置 HF_ENDPOINT 环境变量，因为我们是离线加载
# os.environ['HF_ENDPOINT'] = 'https://modelscope.cn/api/v1' 

def generate_embeddings_from_local(
    processed_data_path='./data_BSGAM/processed_data_bsgam_split.pkl',
    # --- [核心修改] 将模型名称改为本地文件夹路径 ---
    local_model_path='/home/zhengdenggao/LLMs/models/Qwen3-Embedding-8B', 
    output_path='./data_BSGAM/pretrained_embeddings_qwen3_8b_v1.pt',
    batch_size=8
):
    print(f"--- 开始从本地路径 '{local_model_path}' 加载模型生成嵌入 ---")

    # 硬件不足时，可以尝试在CPU上运行，但会非常慢
    # device = "cpu"
    device = "cuda:0"
    print(f"使用设备: {device} (自动模式)")

    if not os.path.exists(local_model_path):
        print(f"错误: 模型路径不存在 '{local_model_path}'")
        print("请先使用 'modelscope download ...' 命令下载模型。")
        return

    try:
        with open(processed_data_path, 'rb') as f: data = pickle.load(f)
    except FileNotFoundError:
        print(f"错误: 未找到数据文件 {processed_data_path}"); return

    id_to_symptom = data['id_to_symptom']
    id_to_herb = data['id_to_herb']
    
    print(f"正在从本地加载模型...")
    try:
        # SentenceTransformer可以直接加载一个本地文件夹
        model = SentenceTransformer(
            local_model_path,
            model_kwargs={"device_map": "auto"}, # 即使是本地加载，device_map依然需要
            tokenizer_kwargs={"padding_side": "left"},
            trust_remote_code=True
        )
        print("模型加载成功！")
    except Exception as e:
        # 如果仍然报 accelerate 的错，说明这个库是 device_map="auto" 的硬性要求
        print(f"模型加载失败！错误: {e}")
        print("这很可能仍然是缺少 'accelerate' 库。请运行 'pip install accelerate'。")
        return
        
    # ... 后续的编码和保存逻辑完全不变 ...
    symptom_texts = id_to_symptom
    herb_texts = id_to_herb
    symptom_instruction = "为中医药学中的临床症状生成一个具有代表性的向量: "
    herb_instruction = "为中医药学中的中草药生成一个具有代表性的向量: "

    print(f"开始编码 {len(symptom_texts)} 个症状...")
    symptom_embeddings = model.encode(
        symptom_texts, batch_size=batch_size, show_progress_bar=True,
        convert_to_tensor=True, prompt=symptom_instruction + "{text}"
    )

    print(f"开始编码 {len(herb_texts)} 个草药...")
    herb_embeddings = model.encode(
        herb_texts, batch_size=batch_size, show_progress_bar=True,
        convert_to_tensor=True, prompt=herb_instruction + "{text}"
    )

    all_embeddings = torch.cat([symptom_embeddings, herb_embeddings], dim=0).cpu()
    
    print("编码完成！")
    print(f"生成的嵌入矩阵形状: {all_embeddings.shape}")

    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir): os.makedirs(output_dir)

    torch.save(all_embeddings, output_path)
    print(f"预训练嵌入向量已成功保存到: {output_path}")

if __name__ == '__main__':
    generate_embeddings_from_local()