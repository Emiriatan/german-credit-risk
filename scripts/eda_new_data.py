#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信用风险预测 - 使用新数据集重新进行EDA分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置样式
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# 读取新数据集
print("=== 正在读取新数据集 ===")
df = pd.read_csv('german_credit_data[new].csv', index_col=0)
print(f"数据集形状: {df.shape}")
print(f"数据集特征: {list(df.columns)}")

# 检查Risk列
print("\n" + "="*50)
print("Risk列分析")
print("="*50)
print("Risk值分布:")
risk_counts = df['Risk'].value_counts()
risk_percentage = (risk_counts / len(df)) * 100
risk_df = pd.DataFrame({
    '数量': risk_counts,
    '百分比': risk_percentage.round(2)
})
print(risk_df)

# 可视化Risk分布
plt.figure(figsize=(8, 6))
risk_counts.plot(kind='pie', autopct='%1.1f%%', colors=['#66b3ff', '#ff9999'])
plt.title('真实Risk分布', fontweight='bold')
plt.axis('equal')
plt.tight_layout()
plt.savefig('real_risk_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 1. 数据质量检查
print("\n" + "="*50)
print("1. 数据质量检查")
print("="*50)

# 基本信息
print("\n数据基本信息:")
print(df.info())

# 缺失值分析
print("\n缺失值统计:")
missing_values = df.isnull().sum()
missing_percentage = (missing_values / len(df)) * 100
missing_df = pd.DataFrame({
    '缺失值数量': missing_values,
    '缺失值比例': missing_percentage
})
print(missing_df[missing_df['缺失值数量'] > 0])

# 数值特征统计
print("\n数值特征统计描述:")
print(df.describe())

# 2. Risk与其他特征的关系分析
print("\n" + "="*50)
print("2. Risk与其他特征的关系分析")
print("="*50)

# 数值特征vs Risk
numeric_features = ['Age', 'Credit amount', 'Duration']

for feature in numeric_features:
    print(f"\n=== {feature} vs Risk ===")
    
    # 按Risk分组统计
    risk_stats = df.groupby('Risk')[feature].agg(['mean', 'median', 'std'])
    print(risk_stats)
    
    # 可视化
    plt.figure(figsize=(12, 5))
    
    # 箱线图
    plt.subplot(1, 2, 1)
    sns.boxplot(x='Risk', y=feature, data=df)
    plt.title(f'{feature} vs Risk', fontweight='bold')
    
    # 密度图
    plt.subplot(1, 2, 2)
    for risk_type in df['Risk'].unique():
        sns.kdeplot(df[df['Risk'] == risk_type][feature], 
                   label=risk_type, alpha=0.7)
    plt.title(f'{feature} 密度分布', fontweight='bold')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'{feature.lower().replace(" ", "_")}_vs_risk.png', dpi=300, bbox_inches='tight')
    plt.show()

# 分类特征vs Risk
categorical_features = ['Sex', 'Job', 'Housing', 'Purpose', 'Saving accounts', 'Checking account']

for feature in categorical_features:
    print(f"\n=== {feature} vs Risk ===")
    
    # 交叉表
    cross_tab = pd.crosstab(df[feature], df['Risk'], margins=True)
    print("交叉表:")
    print(cross_tab)
    
    # 计算风险率
    risk_rate = pd.crosstab(df[feature], df['Risk'], normalize='index') * 100
    print(f"\n{feature}的风险率 (%):")
    print(risk_rate.round(2))
    
    # 可视化
    plt.figure(figsize=(10, 6))
    
    if len(df[feature].unique()) <= 5:
        # 堆叠条形图
        cross_tab_plot = pd.crosstab(df[feature], df['Risk'])
        cross_tab_plot.plot(kind='bar', stacked=True, ax=plt.gca())
        plt.title(f'{feature} vs Risk', fontweight='bold')
        plt.ylabel('数量')
        plt.legend(title='Risk')
    else:
        # 风险率条形图
        risk_rate['bad'].sort_values().plot(kind='barh', color='coral')
        plt.title(f'{feature} 风险率 (bad %)', fontweight='bold')
        plt.xlabel('风险率 (%)')
    
    plt.tight_layout()
    plt.savefig(f'{feature.lower().replace(" ", "_")}_vs_risk.png', dpi=300, bbox_inches='tight')
    plt.show()

# 3. 相关性分析
print("\n" + "="*50)
print("3. 相关性分析")
print("="*50)

# 将Risk编码为数值用于相关性分析
df_encoded = df.copy()
df_encoded['Risk_encoded'] = (df_encoded['Risk'] == 'bad').astype(int)

# 计算相关性
numeric_cols = ['Age', 'Job', 'Credit amount', 'Duration', 'Risk_encoded']
correlation_matrix = df_encoded[numeric_cols].corr()

print("数值特征相关性矩阵:")
print(correlation_matrix.round(3))

# 可视化相关性矩阵
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, fmt='.3f')
plt.title('特征相关性矩阵 (包含Risk)', fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_with_risk.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "="*50)
print("=== 新数据集EDA完成！ ===")
print("="*50)
print("生成的文件:")
print("- real_risk_distribution.png")
for feature in numeric_features:
    print(f"- {feature.lower().replace(' ', '_')}_vs_risk.png")
for feature in categorical_features:
    print(f"- {feature.lower().replace(' ', '_')}_vs_risk.png")
print("- correlation_with_risk.png")