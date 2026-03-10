"""
通用数据洞察脚本 - 信贷风险建模专用版
适用于处理大型数据集（>1GB），支持分块读取
功能：数据概览、变量分析、相关性分析、异常值检测、数据质量评估
作者：信贷风险建模师
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
from collections import defaultdict
from datetime import datetime
import json

warnings.filterwarnings('ignore')

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-darkgrid')

# ============================================================================
# 配置区域
# ============================================================================
CONFIG = {
    'file_path': r'd:\temp\风险监控\accepted_2007_to_2018Q4.csv',  # 修改为您的数据文件路径
    'chunk_size': 50000,  # 分块大小，可根据内存调整
    'sample_rows': 10000,  # 用于详细分析的样本行数
    'max_categories': 20,  # 判断离散型变量的唯一值阈值
    'correlation_threshold': 0.9,  # 高相关阈值
    'missing_rate_threshold': 0.8,  # 高缺失率阈值（80%）
    'target_variable': 'loan_status',  # 目标变量（信贷风险建模）
    'output_dir': r'd:\temp\风险监控\insight_reports'  # 报告输出目录
}


class DataInsight:
    """数据洞察主类"""
    
    def __init__(self, file_path, config=None):
        self.file_path = file_path
        self.config = config or CONFIG
        self.total_rows = 0
        self.sample_df = None
        self.var_info = {}
        
        # 创建输出目录
        os.makedirs(self.config['output_dir'], exist_ok=True)
        
    def print_section_header(self, title):
        """打印分节标题"""
        print("\n" + "=" * 80)
        print(f"  {title}")
        print("=" * 80)
        
    # ========================================================================
    # 1. 数据集基本信息（分块读取）
    # ========================================================================
    def get_basic_info(self):
        """获取数据集基本信息"""
        self.print_section_header("一、数据集基本信息")
        
        # 文件大小
        file_size = os.path.getsize(self.file_path)
        print(f"\n【文件信息】")
        print(f"  文件路径: {self.file_path}")
        print(f"  文件大小: {file_size / (1024**3):.2f} GB ({file_size / (1024**2):.2f} MB)")
        print(f"  分块大小: {self.config['chunk_size']:,} 行/块")
        
        # 读取样本数据
        print(f"\n【读取样本数据】（前 {self.config['sample_rows']:,} 行）...")
        self.sample_df = pd.read_csv(self.file_path, nrows=self.config['sample_rows'])
        
        # 统计总行数（分块读取）
        print(f"\n【统计总行数】（分块读取中，请稍候...）")
        chunk_size = self.config['chunk_size']
        self.total_rows = 0
        for i, chunk in enumerate(pd.read_csv(self.file_path, chunksize=chunk_size)):
            self.total_rows += len(chunk)
            if (i + 1) % 10 == 0:
                print(f"  已处理 {(i+1) * chunk_size:,} 行...")
        print(f"  ✓ 统计完成")
        
        # 数据集形状
        print(f"\n【数据集形状】")
        print(f"  总行数: {self.total_rows:,} 行")
        print(f"  总列数: {len(self.sample_df.columns)} 列")
        
        # 内存估算
        sample_memory = self.sample_df.memory_usage(deep=True).sum()
        estimated_memory = sample_memory * (self.total_rows / self.config['sample_rows'])
        print(f"\n【内存估算】")
        print(f"  样本内存: {sample_memory / (1024**2):.2f} MB")
        print(f"  完整数据集估算: {estimated_memory / (1024**3):.2f} GB")
        
        return self
    
    # ========================================================================
    # 2. 变量信息分析
    # ========================================================================
    def analyze_variables(self):
        """分析所有变量信息"""
        self.print_section_header("二、变量信息分析")
        
        print(f"\n正在分析 {len(self.sample_df.columns)} 个变量...")
        
        # 分块统计缺失值
        print(f"  - 统计缺失值（分块读取）...")
        missing_counts = defaultdict(int)
        total_counts = defaultdict(int)
        
        chunk_size = self.config['chunk_size']
        for chunk in pd.read_csv(self.file_path, chunksize=chunk_size):
            for col in chunk.columns:
                missing_counts[col] += chunk[col].isna().sum()
                total_counts[col] += len(chunk)
        
        # 分析每个变量
        var_list = []
        for col in self.sample_df.columns:
            var_dict = {
                '变量名': col,
                '数据类型': str(self.sample_df[col].dtype),
                '缺失数量': missing_counts[col],
                '缺失率': f"{missing_counts[col] / total_counts[col] * 100:.2f}%",
                '非空数量': total_counts[col] - missing_counts[col]
            }
            
            # 判断变量类型（连续型/离散型）
            if self.sample_df[col].dtype in ['int64', 'float64']:
                unique_count = self.sample_df[col].nunique()
                if unique_count <= self.config['max_categories']:
                    var_dict['变量类型'] = '离散型'
                else:
                    var_dict['变量类型'] = '连续型'
                
                # 数值分布信息
                var_dict['最小值'] = self.sample_df[col].min()
                var_dict['最大值'] = self.sample_df[col].max()
                var_dict['均值'] = self.sample_df[col].mean()
                var_dict['中位数'] = self.sample_df[col].median()
                var_dict['标准差'] = self.sample_df[col].std()
                
                # 量纲判断
                value_range = var_dict['最大值'] - var_dict['最小值']
                if value_range > 10000:
                    var_dict['量纲'] = '大'
                elif value_range > 100:
                    var_dict['量纲'] = '中'
                else:
                    var_dict['量纲'] = '小'
                    
            elif self.sample_df[col].dtype == 'object':
                unique_count = self.sample_df[col].nunique()
                var_dict['变量类型'] = '文本型/分类型'
                var_dict['唯一值数量'] = unique_count
                var_dict['最常见值'] = self.sample_df[col].mode()[0] if len(self.sample_df[col].mode()) > 0 else None
                var_dict['量纲'] = 'N/A'
            else:
                var_dict['变量类型'] = '其他'
                var_dict['量纲'] = 'N/A'
            
            var_list.append(var_dict)
        
        self.var_info = pd.DataFrame(var_list)
        
        # 打印变量信息表
        print(f"\n【变量汇总表】")
        display_cols = ['变量名', '数据类型', '变量类型', '缺失率', '量纲']
        if len(self.var_info) <= 30:
            print(self.var_info[display_cols].to_string(index=False))
        else:
            print(f"变量数量较多（{len(self.var_info)} 个），显示前20个：")
            print(self.var_info[display_cols].head(20).to_string(index=False))
            print(f"\n... 省略 {len(self.var_info) - 20} 个变量")
        
        # 缺失值统计摘要
        print(f"\n【缺失值摘要】")
        high_missing = self.var_info[self.var_info['缺失率'].str.rstrip('%').astype(float) > 
                                      self.config['missing_rate_threshold'] * 100]
        if len(high_missing) > 0:
            print(f"  ⚠ 高缺失率变量（>{self.config['missing_rate_threshold']*100}%）: {len(high_missing)} 个")
            print(f"  {high_missing[['变量名', '缺失率']].to_string(index=False)}")
        else:
            print(f"  ✓ 无高缺失率变量")
        
        # 保存完整变量信息
        output_path = os.path.join(self.config['output_dir'], '变量信息表.csv')
        self.var_info.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\n  ✓ 变量信息已保存至: {output_path}")
        
        return self
    
    # ========================================================================
    # 3. 数据预览
    # ========================================================================
    def preview_data(self):
        """打印前10行数据"""
        self.print_section_header("三、数据预览（前10行）")
        
        print("\n【前10行数据】")
        print(self.sample_df.head(10).to_string())
        
        print(f"\n【数据类型详情】")
        print(self.sample_df.dtypes.to_string())
        
        return self
    
    # ========================================================================
    # 4. 相关性分析与热力图
    # ========================================================================
    def analyze_correlation(self):
        """分析数值型变量相关性并绘制热力图"""
        self.print_section_header("四、相关性分析")
        
        # 选取数值型变量
        numeric_cols = self.sample_df.select_dtypes(include=[np.number]).columns.tolist()
        
        print(f"\n【数值型变量】共 {len(numeric_cols)} 个")
        
        if len(numeric_cols) < 2:
            print("  ⚠ 数值型变量不足，无法进行相关性分析")
            return self
        
        # 计算相关系数矩阵
        print(f"\n【计算相关系数矩阵】...")
        corr_matrix = self.sample_df[numeric_cols].corr()
        
        # 识别高相关变量对
        print(f"\n【高相关变量对】（|r| > {self.config['correlation_threshold']}）")
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > self.config['correlation_threshold']:
                    high_corr_pairs.append({
                        '变量1': corr_matrix.columns[i],
                        '变量2': corr_matrix.columns[j],
                        '相关系数': corr_val
                    })
        
        if high_corr_pairs:
            high_corr_df = pd.DataFrame(high_corr_pairs)
            print(high_corr_df.to_string(index=False))
            print(f"\n  ⚠ 发现 {len(high_corr_pairs)} 对高相关变量，建模时需考虑多重共线性问题")
        else:
            print("  ✓ 未发现高相关变量对")
        
        # 绘制热力图
        print(f"\n【绘制相关热力图】...")
        
        # 如果变量太多，只显示部分
        if len(numeric_cols) > 30:
            print(f"  变量数量较多，显示前30个变量的热力图")
            plot_cols = numeric_cols[:30]
            corr_plot = corr_matrix.loc[plot_cols, plot_cols]
        else:
            corr_plot = corr_matrix
        
        fig, ax = plt.subplots(figsize=(16, 14))
        sns.heatmap(corr_plot, annot=False, cmap='RdBu_r', center=0,
                    square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                    ax=ax)
        ax.set_title('数值型变量相关热力图', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # 保存图表
        output_path = os.path.join(self.config['output_dir'], '相关热力图.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ 热力图已保存至: {output_path}")
        plt.close()
        
        # 保存相关系数矩阵
        corr_path = os.path.join(self.config['output_dir'], '相关系数矩阵.csv')
        corr_matrix.to_csv(corr_path, encoding='utf-8-sig')
        print(f"  ✓ 相关系数矩阵已保存至: {corr_path}")
        
        return self
    
    # ========================================================================
    # 5. 信贷风险建模补充分析
    # ========================================================================
    def credit_risk_analysis(self):
        """信贷风险建模专用分析"""
        self.print_section_header("五、信贷风险建模专用分析")
        
        # 5.1 目标变量分析
        print(f"\n【5.1 目标变量分析】")
        target = self.config['target_variable']
        
        if target in self.sample_df.columns:
            print(f"  目标变量: {target}")
            
            # 目标变量分布
            target_counts = self.sample_df[target].value_counts()
            target_pct = self.sample_df[target].value_counts(normalize=True) * 100
            
            print(f"\n  目标变量分布:")
            for val, count in target_counts.items():
                print(f"    {val}: {count:,} ({target_pct[val]:.2f}%)")
            
            # 样本不平衡检查
            if len(target_counts) == 2:
                imbalance_ratio = target_counts.iloc[0] / target_counts.iloc[1]
                print(f"\n  样本不平衡比例: {imbalance_ratio:.2f}:1")
                if imbalance_ratio > 3 or imbalance_ratio < 0.33:
                    print(f"  ⚠ 存在样本不平衡问题，建模时需采用采样技术（SMOTE、过采样/欠采样）")
            
            # 绘制目标变量分布图
            fig, ax = plt.subplots(figsize=(10, 6))
            target_counts.plot(kind='bar', ax=ax, color='steelblue', edgecolor='black')
            ax.set_title(f'目标变量分布: {target}', fontsize=14, fontweight='bold')
            ax.set_xlabel(target)
            ax.set_ylabel('样本数量')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            
            output_path = os.path.join(self.config['output_dir'], f'目标变量分布_{target}.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ 目标变量分布图已保存至: {output_path}")
            plt.close()
        else:
            print(f"  ⚠ 目标变量 '{target}' 不在数据集中")
        
        # 5.2 异常值检测
        print(f"\n【5.2 异常值检测】（基于IQR方法）")
        numeric_cols = self.sample_df.select_dtypes(include=[np.number]).columns.tolist()
        
        outlier_info = []
        for col in numeric_cols[:20]:  # 只检测前20个数值变量
            Q1 = self.sample_df[col].quantile(0.25)
            Q3 = self.sample_df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = self.sample_df[(self.sample_df[col] < lower_bound) | 
                                       (self.sample_df[col] > upper_bound)][col]
            
            if len(outliers) > 0:
                outlier_info.append({
                    '变量名': col,
                    '异常值数量': len(outliers),
                    '异常值比例': f"{len(outliers) / len(self.sample_df) * 100:.2f}%",
                    '下界': lower_bound,
                    '上界': upper_bound
                })
        
        if outlier_info:
            outlier_df = pd.DataFrame(outlier_info)
            print(outlier_df.to_string(index=False))
            print(f"\n  ⚠ 发现 {len(outlier_info)} 个变量存在异常值")
            print(f"  建议: 根据业务理解判断异常值处理方式（删除、截断、分箱等）")
        else:
            print("  ✓ 未发现明显异常值")
        
        # 5.3 类别变量分布分析
        print(f"\n【5.3 类别变量分布分析】")
        categorical_cols = self.sample_df.select_dtypes(include=['object']).columns.tolist()
        
        print(f"  类别型变量数量: {len(categorical_cols)}")
        
        # 分析关键类别变量（唯一值数量 < 20）
        key_cat_cols = [col for col in categorical_cols 
                        if self.sample_df[col].nunique() < 20]
        
        if key_cat_cols:
            print(f"  关键类别变量（唯一值<20）: {len(key_cat_cols)} 个")
            
            # 绘制关键类别变量分布
            n_plots = min(len(key_cat_cols), 9)  # 最多绘制9个
            fig, axes = plt.subplots(3, 3, figsize=(18, 12))
            axes = axes.ravel()
            
            for idx, col in enumerate(key_cat_cols[:n_plots]):
                self.sample_df[col].value_counts().head(10).plot(
                    kind='bar', ax=axes[idx], color='steelblue', edgecolor='black')
                axes[idx].set_title(f'{col}', fontsize=11, fontweight='bold')
                axes[idx].set_xlabel('')
                axes[idx].tick_params(axis='x', rotation=45)
            
            # 隐藏多余的子图
            for idx in range(n_plots, 9):
                axes[idx].set_visible(False)
            
            plt.suptitle('关键类别变量分布', fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            output_path = os.path.join(self.config['output_dir'], '类别变量分布.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ 类别变量分布图已保存至: {output_path}")
            plt.close()
        
        # 5.4 数据泄露风险检查
        print(f"\n【5.4 数据泄露风险检查】")
        
        # 信贷风险建模中常见的泄露变量
        leakage_keywords = ['pymnt', 'recover', 'last_credit', 'next_pymnt', 
                           'total_rec', 'collection', 'settlement', 'hardship',
                           'debt_settlement', 'charge']
        
        potential_leakage = []
        for col in self.sample_df.columns:
            if any(keyword in col.lower() for keyword in leakage_keywords):
                potential_leakage.append(col)
        
        if potential_leakage:
            print(f"  ⚠ 潜在数据泄露变量: {len(potential_leakage)} 个")
            for col in potential_leakage:
                print(f"    - {col}")
            print(f"\n  建议: 这些变量可能包含预测时不可用的信息，建模前需移除")
        else:
            print("  ✓ 未发现明显数据泄露风险")
        
        # 5.5 关键信贷变量分析
        print(f"\n【5.5 关键信贷变量分析】")
        
        credit_vars = {
            'loan_amnt': '贷款金额',
            'int_rate': '利率',
            'annual_inc': '年收入',
            'dti': '债务收入比',
            'fico_range_low': 'FICO信用分数下限',
            'revol_util': '循环信贷使用率',
            'installment': '月还款额'
        }
        
        existing_vars = {k: v for k, v in credit_vars.items() if k in self.sample_df.columns}
        
        if existing_vars:
            print(f"  检测到关键信贷变量: {len(existing_vars)} 个")
            
            # 绘制关键变量分布
            n_vars = len(existing_vars)
            fig, axes = plt.subplots(2, 4, figsize=(20, 10))
            axes = axes.ravel()
            
            for idx, (var, var_name) in enumerate(existing_vars.items()):
                data = self.sample_df[var].dropna()
                axes[idx].hist(data, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
                axes[idx].set_title(f'{var_name}\n({var})', fontsize=11, fontweight='bold')
                axes[idx].set_xlabel('数值')
                axes[idx].set_ylabel('频数')
                
                # 添加统计信息
                mean_val = data.mean()
                median_val = data.median()
                axes[idx].axvline(mean_val, color='red', linestyle='--', label=f'均值: {mean_val:.2f}')
                axes[idx].axvline(median_val, color='green', linestyle='--', label=f'中位数: {median_val:.2f}')
                axes[idx].legend(fontsize=8)
            
            # 隐藏多余的子图
            for idx in range(n_vars, 8):
                axes[idx].set_visible(False)
            
            plt.suptitle('关键信贷变量分布', fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            output_path = os.path.join(self.config['output_dir'], '关键信贷变量分布.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ 关键信贷变量分布图已保存至: {output_path}")
            plt.close()
            
            # 打印统计信息
            print(f"\n  关键信贷变量统计:")
            for var, var_name in existing_vars.items():
                data = self.sample_df[var].dropna()
                print(f"    {var_name} ({var}):")
                print(f"      均值: {data.mean():.2f}, 中位数: {data.median():.2f}, 标准差: {data.std():.2f}")
        
        # 5.6 时间变量分析
        print(f"\n【5.6 时间变量分析】")
        
        # 检查是否有时间相关变量
        time_keywords = ['date', 'time', 'issue', 'last', 'earliest', 'sec_app']
        time_cols = [col for col in self.sample_df.columns 
                     if any(keyword in col.lower() for keyword in time_keywords)]
        
        if time_cols:
            print(f"  检测到时间相关变量: {len(time_cols)} 个")
            for col in time_cols[:10]:
                print(f"    - {col}")
            if len(time_cols) > 10:
                print(f"    ... 省略 {len(time_cols) - 10} 个")
            print(f"\n  建议: 检查时间变量的格式，必要时进行特征工程（提取年、月、季度等）")
        
        # 5.7 数据质量评分
        print(f"\n【5.7 数据质量评分】")
        
        # 计算各项质量指标
        total_cells = self.total_rows * len(self.sample_df.columns)
        
        # 缺失率
        missing_info = self.var_info['缺失率'].str.rstrip('%').astype(float)
        avg_missing_rate = missing_info.mean()
        
        # 高缺失变量比例
        high_missing_pct = (missing_info > self.config['missing_rate_threshold'] * 100).sum() / len(missing_info) * 100
        
        # 评分（满分100）
        quality_score = 100 - (avg_missing_rate * 0.5 + high_missing_pct * 0.3)
        
        print(f"  数据质量评分: {quality_score:.1f}/100")
        print(f"  - 平均缺失率: {avg_missing_rate:.2f}%")
        print(f"  - 高缺失变量比例: {high_missing_pct:.2f}%")
        
        if quality_score >= 80:
            print(f"  评级: 优秀 ✓")
        elif quality_score >= 60:
            print(f"  评级: 良好")
        else:
            print(f"  评级: 需改进 ⚠")
        
        return self
    
    # ========================================================================
    # 6. 生成洞察报告
    # ========================================================================
    def generate_report(self):
        """生成完整洞察报告"""
        self.print_section_header("六、数据洞察报告总结")
        
        print(f"\n【报告生成时间】")
        print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        print(f"\n【报告输出目录】")
        print(f"  {self.config['output_dir']}")
        
        print(f"\n【已生成文件】")
        output_files = os.listdir(self.config['output_dir'])
        for f in output_files:
            print(f"  - {f}")
        
        print(f"\n【关键洞察摘要】")
        print(f"  1. 数据规模: {self.total_rows:,} 行 × {len(self.sample_df.columns)} 列")
        print(f"  2. 变量类型: 连续型 {len(self.var_info[self.var_info['变量类型'] == '连续型'])} 个, "
              f"离散型 {len(self.var_info[self.var_info['变量类型'] == '离散型'])} 个, "
              f"文本型/分类型 {len(self.var_info[self.var_info['变量类型'] == '文本型/分类型'])} 个")
        
        # 建议列表
        print(f"\n【建模建议】")
        suggestions = [
            "1. 数据预处理: 处理高缺失率变量（删除或填充）",
            "2. 特征工程: 对类别变量进行编码（One-Hot、Label Encoding、Target Encoding）",
            "3. 特征选择: 移除高相关变量对中的一个，避免多重共线性",
            "4. 异常值处理: 根据业务理解处理异常值",
            "5. 数据泄露检查: 确保建模特征中不包含预测时不可用的信息",
            "6. 样本不平衡处理: 如目标变量不平衡，采用SMOTE、过采样/欠采样技术",
            "7. 数据标准化: 对量纲差异大的数值变量进行标准化（StandardScaler、MinMaxScaler）"
        ]
        for sug in suggestions:
            print(f"  {sug}")
        
        print("\n" + "=" * 80)
        print("数据洞察分析完成！")
        print("=" * 80)
        
        return self
    
    # ========================================================================
    # 主执行函数
    # ========================================================================
    def run(self):
        """执行完整的数据洞察分析"""
        start_time = datetime.now()
        
        print("\n" + "=" * 80)
        print("  通用数据洞察分析 - 信贷风险建模专用版")
        print("=" * 80)
        print(f"开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        try:
            # 执行各项分析
            self.get_basic_info()
            self.analyze_variables()
            self.preview_data()
            self.analyze_correlation()
            self.credit_risk_analysis()
            self.generate_report()
            
        except Exception as e:
            print(f"\n❌ 分析过程中发生错误: {str(e)}")
            import traceback
            traceback.print_exc()
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        print(f"\n总耗时: {duration:.2f} 秒")


# ============================================================================
# 主程序入口
# ============================================================================
if __name__ == "__main__":
    # 创建数据洞察实例
    insight = DataInsight(CONFIG['file_path'], CONFIG)
    
    # 执行分析
    insight.run()
