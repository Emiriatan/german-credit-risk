#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信用风险预测 - 新数据集快速EDA分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 读取新数据集
print("=== 正在读取新数据集 ===")
df = pd.read_csv('german_credit_data[new].csv', index_col=0)
print(f"数据集形状: {df.shape}")
print(f"数据集特征: {list(df.columns)}")

# Risk分析
print("\n" + "="*50)
print("Risk分析")
print("="*50)
risk_counts = df['Risk'].value_counts()
risk_percentage = (risk_counts / len(df)) * 100
risk_df = pd.DataFrame({
    '数量': risk_counts,
    '百分比': risk_percentage.round(2)
})
print("Risk分布:")
print(risk_df)

# 缺失值分析
print("\n" + "="*50)
print("缺失值分析")
print("="*50)
missing_values = df.isnull().sum()
missing_percentage = (missing_values / len(df)) * 100
missing_df = pd.DataFrame({
    '缺失值数量': missing_values,
    '缺失值比例': missing_percentage.round(2)
})
print(missing_df[missing_df['缺失值数量'] > 0])

# 数值特征vs Risk统计
print("\n" + "="*50)
print("数值特征vs Risk统计")
print("="*50)
numeric_features = ['Age', 'Credit amount', 'Duration']

for feature in numeric_features:
    print(f"\n{feature}:")
    risk_stats = df.groupby('Risk')[feature].agg(['mean', 'median', 'std'])
    print(risk_stats.round(2))

# 分类特征风险率
print("\n" + "="*50)
print("分类特征风险率分析")
print("="*50)
categorical_features = ['Sex', 'Job', 'Housing', 'Purpose', 'Saving accounts', 'Checking account']

for feature in categorical_features:
    print(f"\n{feature} 风险率:")
    risk_rate = pd.crosstab(df[feature], df['Risk'], normalize='index') * 100
    print(risk_rate.round(2))

# 相关性分析
print("\n" + "="*50)
print("相关性分析")
print("="*50)
df_encoded = df.copy()
df_encoded['Risk_encoded'] = (df_encoded['Risk'] == 'bad').astype(int)
numeric_cols = ['Age', 'Job', 'Credit amount', 'Duration', 'Risk_encoded']
correlation_matrix = df_encoded[numeric_cols].corr()
print("相关性矩阵:")
print(correlation_matrix.round(3))

# 生成关键可视化
plt.style.use('seaborn-v0_8')

# 1. Risk分布图
plt.figure(figsize=(8, 6))
risk_counts.plot(kind='pie', autopct='%1.1f%%', colors=['#66b3ff', '#ff9999'])
plt.title('真实Risk分布', fontweight='bold')
plt.axis('equal')
plt.tight_layout()
plt.savefig('real_risk_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. 数值特征vs Risk箱线图
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for i, feature in enumerate(numeric_features):
    sns.boxplot(x='Risk', y=feature, data=df, ax=axes[i])
    axes[i].set_title(f'{feature} vs Risk', fontweight='bold')
plt.tight_layout()
plt.savefig('numeric_features_vs_risk.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. 相关性热力图
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, fmt='.3f')
plt.title('特征相关性矩阵 (包含Risk)', fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_with_risk.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "="*50)
print("=== 新数据集快速EDA完成！ ===")
print("="*50)
print("关键发现:")
print(f"1. Risk分布: {risk_percentage['good']:.1f}% good, {risk_percentage['bad']:.1f}% bad")
print("2. 高风险特征:")
for feature in numeric_features:
    mean_diff = df.groupby('Risk')[feature].mean()['bad'] - df.groupby('Risk')[feature].mean()['good']
    if mean_diff > 0:
        print(f"   - {feature}: bad比good平均高{mean_diff:.2f}")
    else:
        print(f"   - {feature}: bad比good平均低{abs(mean_diff):.2f}")
print("3. 缺失值需要处理: Saving accounts和Checking account")
print("\n生成的文件:")
print("- real_risk_distribution.png")
print("- numeric_features_vs_risk.png")
print("- correlation_with_risk.png")