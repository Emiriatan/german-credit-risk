#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信用风险预测 - 建立基线模型
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置样式
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=== 开始建立基线模型 ===")

# 加载处理后的数据
print("1. 加载数据...")
data = pd.read_csv('processed_data_new.csv')
X = data.drop('Risk', axis=1)
y = data['Risk']

# 将目标变量转换为数值
y = (y == 'bad').astype(int)  # bad=1, good=0

print(f"特征矩阵形状: {X.shape}")
print(f"目标变量分布: {np.bincount(y)}")

# 数据分割
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 特征标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"训练集大小: {X_train.shape}")
print(f"测试集大小: {X_test.shape}")

# 定义模型
print("\n" + "="*50)
print("2. 定义基线模型")
print("="*50)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'SVM': SVC(random_state=42, probability=True),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss')
}

# 训练和评估模型
print("\n" + "="*50)
print("3. 训练和评估模型")
print("="*50)

results = {}
roc_curves = {}

for name, model in models.items():
    print(f"\n=== {name} ===")
    
    # 训练模型
    if name in ['SVM', 'KNN']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # 计算指标
    accuracy = np.mean(y_pred == y_test)
    auc_score = roc_auc_score(y_test, y_pred_proba)
    
    # 交叉验证
    if name in ['SVM', 'KNN']:
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
    else:
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
    
    # 保存结果
    results[name] = {
        'accuracy': accuracy,
        'auc': auc_score,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'model': model
    }
    
    # 保存ROC曲线数据
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_curves[name] = {'fpr': fpr, 'tpr': tpr, 'auc': auc_score}
    
    print(f"准确率: {accuracy:.4f}")
    print(f"AUC分数: {auc_score:.4f}")
    print(f"交叉验证AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # 分类报告
    print("\n分类报告:")
    print(classification_report(y_test, y_pred, target_names=['good', 'bad']))

# 创建结果比较表
print("\n" + "="*50)
print("4. 模型性能比较")
print("="*50)

results_df = pd.DataFrame(results).T
results_df = results_df[['accuracy', 'auc', 'cv_mean', 'cv_std']]
results_df.columns = ['准确率', 'AUC', '交叉验证AUC', '交叉验证标准差']
results_df = results_df.sort_values('AUC', ascending=False)

print(results_df.round(4))

# 可视化结果
plt.figure(figsize=(15, 10))

# 1. AUC分数比较
plt.subplot(2, 2, 1)
results_df['AUC'].sort_values().plot(kind='barh', color='skyblue')
plt.title('模型AUC分数比较', fontweight='bold')
plt.xlabel('AUC分数')

# 2. 交叉验证AUC比较
plt.subplot(2, 2, 2)
results_df['交叉验证AUC'].sort_values().plot(kind='barh', color='lightcoral')
plt.title('模型交叉验证AUC比较', fontweight='bold')
plt.xlabel('交叉验证AUC')

# 3. 准确率比较
plt.subplot(2, 2, 3)
results_df['准确率'].sort_values().plot(kind='barh', color='lightgreen')
plt.title('模型准确率比较', fontweight='bold')
plt.xlabel('准确率')

# 4. ROC曲线
plt.subplot(2, 2, 4)
for name, curve in roc_curves.items():
    plt.plot(curve['fpr'], curve['tpr'], label=f'{name} (AUC = {curve["auc"]:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='随机猜测')
plt.xlabel('假阳性率')
plt.ylabel('真阳性率')
plt.title('所有模型ROC曲线', fontweight='bold')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.savefig('baseline_models_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# 单独的ROC曲线图
plt.figure(figsize=(10, 8))
for name, curve in roc_curves.items():
    plt.plot(curve['fpr'], curve['tpr'], label=f'{name} (AUC = {curve["auc"]:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='随机猜测')
plt.xlabel('假阳性率')
plt.ylabel('真阳性率')
plt.title('基线模型ROC曲线比较', fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('baseline_models_roc.png', dpi=300, bbox_inches='tight')
plt.show()

# 保存最佳模型
best_model_name = results_df.index[0]
best_model = results[best_model_name]['model']
best_auc = results_df.iloc[0]['AUC']

print("\n" + "="*50)
print("5. 最佳模型总结")
print("="*50)
print(f"最佳模型: {best_model_name}")
print(f"最佳AUC分数: {best_auc:.4f}")
print(f"交叉验证AUC: {results_df.iloc[0]['交叉验证AUC']:.4f}")

# 保存模型
import joblib
joblib.dump(best_model, f'best_model_{best_model_name.lower().replace(" ", "_")}.pkl')
joblib.dump(scaler, 'scaler_final.pkl')
print(f"已保存最佳模型: best_model_{best_model_name.lower().replace(' ', '_')}.pkl")

print("\n" + "="*50)
print("=== 基线模型建立完成！ ===")
print("="*50)
print("生成的文件:")
print("- baseline_models_comparison.png")
print("- baseline_models_roc.png")
print(f"- best_model_{best_model_name.lower().replace(' ', '_')}.pkl")
print("- scaler_final.pkl")

print("\n" + "="*50)
print("建模总结")
print("="*50)
print(f"测试了 {len(models)} 个基线模型")
print(f"最佳模型: {best_model_name} (AUC = {best_auc:.4f})")
print(f"特征数量: {X.shape[1]}")
print(f"训练集/测试集: {len(X_train)}/{len(X_test)}")
print("下一步可以进行模型优化和特征重要性分析")