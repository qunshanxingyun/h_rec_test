"""
V4.0分子数据预处理
从TCMKD爬虫数据中提取SMILES信息，生成分子摘要特征
"""
import pandas as pd
import numpy as np
import pickle
import os
from pathlib import Path
import json
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# 尝试导入分子处理库（如果可用）
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski
    from rdkit.Chem import rdMolDescriptors
    RDKIT_AVAILABLE = True
    print("RDKit可用，将使用完整的分子特征")
except ImportError:
    RDKIT_AVAILABLE = False
    print("警告：RDKit不可用，将使用基础分子特征")

class MolecularDataProcessor:
    def __init__(self, data_root=""):
        self.data_root = Path(data_root)
        self.tcmkd_data_dir = self.data_root / "tcmkd_data"
        self.herbs_file = self.data_root / "herbs_contains.csv"
        
        # 结果存储
        self.herb_components = {}  # 中药-成分映射
        self.component_smiles = {}  # 成分-SMILES映射
        self.component_features = {}  # 成分-特征映射
        self.herb_molecular_summary = {}  # 中药-分子摘要映射
        
    def load_herb_list(self):
        """加载中药列表"""
        print("=== 加载中药列表 ===")
        herbs_df = pd.read_csv(self.herbs_file)
        print(f"总中药数：{len(herbs_df)}")
        
        # 过滤有TCMHID的强实体
        strong_herbs = herbs_df.dropna(subset=['TCMHID'])
        print(f"强实体数：{len(strong_herbs)}")
        
        return strong_herbs
    
    def extract_component_data(self, ptm_id, herb_name):
        """提取单个中药的成分数据"""
        # 构建文件路径
        herb_dir = self.tcmkd_data_dir / f"{ptm_id}_{herb_name}"
        ingredients_file = herb_dir / f"{herb_name}_ingredients.csv"
        
        if not ingredients_file.exists():
            print(f"警告：未找到 {herb_name} 的成分文件")
            return []
        
        try:
            ingredients_df = pd.read_csv(ingredients_file)
            
            # 检查必要列是否存在
            required_cols = ['ID', 'Ingredient Name', 'SMILES']
            missing_cols = [col for col in required_cols if col not in ingredients_df.columns]
            if missing_cols:
                print(f"警告：{herb_name} 缺少列: {missing_cols}")
                return []
            
            # 过滤有效的SMILES
            valid_components = []
            for _, row in ingredients_df.iterrows():
                smiles = str(row['SMILES']).strip()
                if smiles and smiles != 'nan' and len(smiles) > 5:
                    component_info = {
                        'id': row['ID'],
                        'name': row['Ingredient Name'],
                        'smiles': smiles,
                        'mw': row.get('MW', None),
                        'logs': row.get('LogS', None),
                        'logd': row.get('LogD', None)
                    }
                    valid_components.append(component_info)
            
            return valid_components
            
        except Exception as e:
            print(f"错误：读取 {herb_name} 数据失败 - {e}")
            return []
    
    def compute_molecular_features(self, smiles):
        """计算分子特征"""
        if RDKIT_AVAILABLE:
            return self._compute_rdkit_features(smiles)
        else:
            return self._compute_basic_features(smiles)
    
    def _compute_rdkit_features(self, smiles):
        """使用RDKit计算完整分子特征"""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            
            features = {
                'mw': Descriptors.MolWt(mol),
                'logp': Descriptors.MolLogP(mol),
                'hbd': Descriptors.NumHDonors(mol),
                'hba': Descriptors.NumHAcceptors(mol),
                'tpsa': Descriptors.TPSA(mol),
                'rotatable_bonds': Descriptors.NumRotatableBonds(mol),
                'aromatic_rings': Descriptors.NumAromaticRings(mol),
                'heavy_atoms': Descriptors.HeavyAtomCount(mol),
                'lipinski_violations': sum([
                    Descriptors.MolWt(mol) > 500,
                    Descriptors.MolLogP(mol) > 5,
                    Descriptors.NumHDonors(mol) > 5,
                    Descriptors.NumHAcceptors(mol) > 10
                ])
            }
            
            # 分子指纹（简化版）
            morgan_fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
            features['fingerprint'] = np.array(morgan_fp)
            
            return features
            
        except Exception as e:
            print(f"RDKit特征计算失败: {e}")
            return None
    
    def _compute_basic_features(self, smiles):
        """计算基础分子特征（不依赖RDKit）"""
        features = {
            'smiles_length': len(smiles),
            'carbon_count': smiles.count('C'),
            'nitrogen_count': smiles.count('N'),
            'oxygen_count': smiles.count('O'),
            'sulfur_count': smiles.count('S'),
            'ring_count': smiles.count('1') + smiles.count('2'),  # 简化的环计数
            'double_bond_count': smiles.count('='),
            'triple_bond_count': smiles.count('#'),
            'branch_count': smiles.count('(')
        }
        
        # 简单的分子指纹（字符频率）
        char_counts = defaultdict(int)
        for char in smiles:
            if char.isalnum():
                char_counts[char] += 1
        
        # 转换为固定长度向量（取前64个最常见字符）
        common_chars = 'CNOSPFClBrIcnospf123456789()=@#[]+-'
        fingerprint = np.array([char_counts.get(char, 0) for char in common_chars])
        features['fingerprint'] = fingerprint
        
        return features
    
    def create_herb_molecular_summary(self, components):
        """为中药创建分子摘要"""
        if not components:
            return None
        
        # 收集所有有效成分的特征
        valid_features = []
        for comp in components:
            features = self.compute_molecular_features(comp['smiles'])
            if features:
                valid_features.append(features)
        
        if not valid_features:
            return None
        
        # 聚合特征
        summary = {}
        
        # 数值特征：计算均值、最大值、最小值
        numeric_keys = ['mw', 'logp', 'hbd', 'hba', 'tpsa', 'rotatable_bonds', 
                       'aromatic_rings', 'heavy_atoms', 'lipinski_violations'] if RDKIT_AVAILABLE else \
                      ['smiles_length', 'carbon_count', 'nitrogen_count', 'oxygen_count', 
                       'sulfur_count', 'ring_count', 'double_bond_count', 'triple_bond_count', 'branch_count']
        
        for key in numeric_keys:
            values = [f[key] for f in valid_features if key in f]
            if values:
                summary[f'{key}_mean'] = np.mean(values)
                summary[f'{key}_max'] = np.max(values)
                summary[f'{key}_min'] = np.min(values)
                summary[f'{key}_std'] = np.std(values)
        
        # 指纹特征：平均池化
        fingerprints = [f['fingerprint'] for f in valid_features if 'fingerprint' in f]
        if fingerprints:
            summary['fingerprint_mean'] = np.mean(fingerprints, axis=0)
            summary['fingerprint_max'] = np.max(fingerprints, axis=0)
        
        # 统计信息
        summary['component_count'] = len(valid_features)
        summary['total_components'] = len(components)
        summary['valid_ratio'] = len(valid_features) / len(components)
        
        return summary
    
    def process_all_herbs(self):
        """处理所有中药的分子数据"""
        print("\n=== 开始处理分子数据 ===")
        
        herbs_df = self.load_herb_list()
        processed_count = 0
        
        for _, row in herbs_df.iterrows():
            ptm_id = row['PTM_id']
            herb_name = row['PTM_name']
            
            print(f"\n处理中药 {ptm_id}: {herb_name}")
            
            # 提取成分数据
            components = self.extract_component_data(ptm_id, herb_name)
            
            if components:
                print(f"  找到 {len(components)} 个有效成分")
                
                # 存储成分信息
                self.herb_components[ptm_id] = components
                
                # 创建分子摘要
                molecular_summary = self.create_herb_molecular_summary(components)
                if molecular_summary:
                    self.herb_molecular_summary[ptm_id] = molecular_summary
                    processed_count += 1
                    print(f"  ✓ 分子摘要创建成功")
                else:
                    print(f"  ✗ 分子摘要创建失败")
            else:
                print(f"  ✗ 未找到有效成分")
        
        print(f"\n处理完成！成功处理 {processed_count}/{len(herbs_df)} 个中药")
        return processed_count
    
    def save_results(self, output_dir="data_molecular_v40"):
        """保存处理结果"""
        print(f"\n=== 保存结果到 {output_dir} ===")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存分子摘要
        molecular_summary_file = f"{output_dir}/herb_molecular_summary.pkl"
        with open(molecular_summary_file, 'wb') as f:
            pickle.dump(self.herb_molecular_summary, f)
        print(f"分子摘要保存到: {molecular_summary_file}")
        
        # 保存成分映射
        components_file = f"{output_dir}/herb_components_mapping.pkl"
        with open(components_file, 'wb') as f:
            pickle.dump(self.herb_components, f)
        print(f"成分映射保存到: {components_file}")
        
        # 生成统计报告
        self.generate_statistics_report(output_dir)
        
        print("所有数据保存完成！")
    
    def generate_statistics_report(self, output_dir):
        """生成数据统计报告"""
        stats = {
            'total_herbs_processed': len(self.herb_molecular_summary),
            'total_components': sum(len(comps) for comps in self.herb_components.values()),
            'avg_components_per_herb': np.mean([len(comps) for comps in self.herb_components.values()]) if self.herb_components else 0,
            'herbs_with_summary': len(self.herb_molecular_summary),
            'feature_type': 'RDKit' if RDKIT_AVAILABLE else 'Basic'
        }
        
        # 成分数量分布
        component_counts = [len(comps) for comps in self.herb_components.values()]
        if component_counts:
            stats['component_distribution'] = {
                'min': min(component_counts),
                'max': max(component_counts),
                'median': np.median(component_counts),
                'q25': np.percentile(component_counts, 25),
                'q75': np.percentile(component_counts, 75)
            }
        
        # 保存统计报告
        stats_file = f"{output_dir}/processing_statistics.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        
        print(f"统计报告保存到: {stats_file}")
        
        # 打印关键统计信息
        print(f"\n=== 处理统计 ===")
        print(f"成功处理中药数: {stats['total_herbs_processed']}")
        print(f"总成分数: {stats['total_components']}")
        print(f"平均每个中药成分数: {stats['avg_components_per_herb']:.1f}")
        print(f"特征类型: {stats['feature_type']}")

def main():
    """主函数"""
    print("V4.0 分子数据预处理开始")
    print("=" * 50)
    
    # 创建处理器
    processor = MolecularDataProcessor()
    
    # 检查数据目录
    if not processor.tcmkd_data_dir.exists():
        print(f"错误：数据目录不存在 - {processor.tcmkd_data_dir}")
        return
    
    if not processor.herbs_file.exists():
        print(f"错误：中药列表文件不存在 - {processor.herbs_file}")
        return
    
    # 处理数据
    processed_count = processor.process_all_herbs()
    
    if processed_count > 0:
        # 保存结果
        processor.save_results()
        print(f"\n🎉 V4.0分子数据预处理完成！处理了 {processed_count} 个中药")
    else:
        print("\n❌ 未能成功处理任何中药数据，请检查数据格式和路径")

if __name__ == '__main__':
    main()