#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信用风险预测 - 新数据集特征工程
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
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
print(f"原始数据集形状: {df.shape}")

# 创建副本用于特征工程
df_fe = df.copy()

print("\n" + "="*50)
print("1. 缺失值处理")
print("="*50)

# 处理缺失值
print("缺失值处理前:")
print(df_fe.isnull().sum()[df_fe.isnull().sum() > 0])

# Saving accounts: 用众数'little'填充
df_fe['Saving accounts'] = df_fe['Saving accounts'].fillna('little')

# Checking account: 创建'unknown'类别
df_fe['Checking account'] = df_fe['Checking account'].fillna('unknown')

print("\n缺失值处理后:")
print(df_fe.isnull().sum()[df_fe.isnull().sum() > 0])

print("\n" + "="*50)
print("2. 特征创建")
print("="*50)

# 年龄分组
df_fe['Age_group'] = pd.cut(df_fe['Age'], 
                           bins=[0, 30, 45, 60, 100], 
                           labels=['young', 'middle', 'senior', 'elderly'])
print("\n年龄分组分布:")
print(df_fe['Age_group'].value_counts())

# 信贷金额/期限比 (月均还款压力)
df_fe['monthly_payment'] = df_fe['Credit amount'] / df_fe['Duration']
print(f"\n月均还款压力 - 均值: {df_fe['monthly_payment'].mean():.2f}")

# 收入估算 (基于Job和储蓄情况)
job_income_map = {0: 1, 1: 1.5, 2: 2, 3: 3}  # 假设的收入倍数
saving_income_map = {'little': 1, 'moderate': 1.5, 'quite rich': 2, 'rich': 3, 'unknown': 1}

df_fe['estimated_income'] = df_fe['Job'].map(job_income_map) * \
                          df_fe['Saving accounts'].map(saving_income_map)

# 债务收入比估算
df_fe['debt_to_income'] = df_fe['monthly_payment'] / df_fe['estimated_income']
print(f"债务收入比 - 均值: {df_fe['debt_to_income'].mean():.2f}")

# 信贷金额分组
df_fe['credit_amount_group'] = pd.qcut(df_fe['Credit amount'], 
                                       q=5, 
                                       labels=['very_low', 'low', 'medium', 'high', 'very_high'])

# 期限分组
df_fe['duration_group'] = pd.cut(df_fe['Duration'], 
                                bins=[0, 12, 24, 36, 60, 100], 
                                labels=['short', 'medium', 'long', 'very_long', 'extended'])

print("\n信贷金额分组分布:")
print(df_fe['credit_amount_group'].value_counts())
print("\n期限分组分布:")
print(df_fe['duration_group'].value_counts())

print("\n" + "="*50)
print("3. 分类变量编码")
print("="*50)

# 识别需要编码的分类特征
categorical_features = ['Sex', 'Housing', 'Purpose', 'Saving accounts', 'Checking account', 
                      'Age_group', 'credit_amount_group', 'duration_group']

# 使用pd.get_dummies进行独热编码，避免哑变量陷阱
df_encoded = pd.get_dummies(df_fe, columns=categorical_features, drop_first=True)

print(f"编码后数据形状: {df_encoded.shape}")
print(f"新增特征数量: {df_encoded.shape[1] - df_fe.shape[1]}")

print("\n" + "="*50)
print("4. 多重共线性检查")
print("="*50)

# 计算数值特征的相关性矩阵
numeric_cols = df_encoded.select_dtypes(include=[np.number]).columns
correlation_matrix = df_encoded[numeric_cols].corr()

# 找出高相关的特征对
high_corr_pairs = []
for i in range(len(correlation_matrix.columns)):
    for j in range(i+1, len(correlation_matrix.columns)):
        if abs(correlation_matrix.iloc[i, j]) > 0.7:
            high_corr_pairs.append((correlation_matrix.columns[i], 
                                 correlation_matrix.columns[j], 
                                 correlation_matrix.iloc[i, j]))

if high_corr_pairs:
    print("发现高相关特征对 (|r| > 0.7):")
    for pair in high_corr_pairs:
        print(f"  {pair[0]} - {pair[1]}: {pair[2]:.3f}")
else:
    print("未发现明显的多重共线性问题 (|r| > 0.7)")

# 可视化相关性矩阵
plt.figure(figsize=(12, 10))
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, mask=mask, cmap='coolwarm', center=0,
            square=True, annot=False, fmt='.2f')
plt.title('特征相关性矩阵', fontweight='bold', fontsize=14)
plt.tight_layout()
plt.savefig('correlation_matrix_new.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "="*50)
print("5. 准备建模数据")
print("="*50)

# 分离特征和目标变量
X = df_encoded.drop(['Risk'], axis=1)
y = df_encoded['Risk']

# 将目标变量编码为数值
le = LabelEncoder()
y_encoded = le.fit_transform(y)

print(f"特征矩阵形状: {X.shape}")
print(f"目标变量形状: {y_encoded.shape}")
print(f"目标变量编码: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# 数据集分割
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)

print(f"\n训练集大小: {X_train.shape}")
print(f"测试集大小: {X_test.shape}")
print(f"训练集风险分布: {np.bincount(y_train)}")
print(f"测试集风险分布: {np.bincount(y_test)}")

# 处理高相关特征
if high_corr_pairs:
    print("\n处理高相关特征:")
    # 删除debt_to_income (与monthly_payment高相关)
    if 'debt_to_income' in X.columns:
        X = X.drop('debt_to_income', axis=1)
        X_train = X_train.drop('debt_to_income', axis=1)
        X_test = X_test.drop('debt_to_income', axis=1)
        print("已删除: debt_to_income")

# 特征标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n最终特征数量: {X_train.shape[1]}")

print("\n" + "="*50)
print("=== 新数据集特征工程完成！ ===")
print("="*50)

# 保存处理后的数据
final_data = pd.concat([X, y], axis=1)
final_data.to_csv('processed_data_new.csv', index=False)
print("已保存处理后的数据: processed_data_new.csv")

# 保存特征列表
feature_names = X.columns.tolist()
with open('feature_names_new.txt', 'w') as f:
    for feature in feature_names:
        f.write(f"{feature}\n")
print("已保存特征列表: feature_names_new.txt")

# 保存标准化器和标签编码器
import joblib
joblib.dump(scaler, 'scaler_new.pkl')
joblib.dump(le, 'label_encoder_new.pkl')
print("已保存标准化器和标签编码器")

print("\n生成的文件:")
print("- correlation_matrix_new.png")
print("- processed_data_new.csv")
print("- feature_names_new.txt")
print("- scaler_new.pkl")
print("- label_encoder_new.pkl")

print("\n" + "="*50)
print("特征工程总结")
print("="*50)
print(f"原始特征数: {df.shape[1]}")
print(f"处理后特征数: {X.shape[1]}")
print(f"目标变量分布: {dict(zip(le.classes_, np.bincount(y_encoded)))}")
print(f"训练集/测试集: {len(X_train)}/{len(X_test)}")
print(f"特征标准化: 已完成")