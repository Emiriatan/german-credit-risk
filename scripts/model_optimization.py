#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信用风险预测 - 模型优化 (超参数调优)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from scipy.stats import randint, uniform
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置样式
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=== 开始模型优化 ===")

# 加载数据
print("1. 加载数据...")
data = pd.read_csv('processed_data_new.csv')
X = data.drop('Risk', axis=1)
y = data['Risk']
y = (y == 'bad').astype(int)  # bad=1, good=0

# 数据分割
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"训练集大小: {X_train.shape}")
print(f"测试集大小: {X_test.shape}")

# 加载基线模型
print("\n" + "="*50)
print("2. 基线模型性能")
print("="*50)

baseline_model = GradientBoostingClassifier(random_state=42)
baseline_model.fit(X_train, y_train)
y_pred_baseline = baseline_model.predict(X_test)
y_pred_proba_baseline = baseline_model.predict_proba(X_test)[:, 1]

baseline_auc = roc_auc_score(y_test, y_pred_proba_baseline)
baseline_accuracy = np.mean(y_pred_baseline == y_test)

print(f"基线模型AUC: {baseline_auc:.4f}")
print(f"基线模型准确率: {baseline_accuracy:.4f}")

# 特征重要性分析
print("\n" + "="*50)
print("3. 特征重要性分析")
print("="*50)

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': baseline_model.feature_importances_
}).sort_values('importance', ascending=False)

print("前15个最重要特征:")
print(feature_importance.head(15))

# 可视化特征重要性
plt.figure(figsize=(12, 8))
top_20_features = feature_importance.head(20)
plt.barh(range(len(top_20_features)), top_20_features['importance'])
plt.yticks(range(len(top_20_features)), top_20_features['feature'])
plt.xlabel('特征重要性')
plt.title('Gradient Boosting - 前20个最重要特征', fontweight='bold')
plt.tight_layout()
plt.savefig('feature_importance_baseline.png', dpi=300, bbox_inches='tight')
plt.show()

# 网格搜索超参数调优
print("\n" + "="*50)
print("4. 网格搜索超参数调优")
print("="*50)

param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 5, 7],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'subsample': [0.8, 0.9, 1.0]
}

print("开始网格搜索...")
grid_search = GridSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print(f"最佳参数: {grid_search.best_params_}")
print(f"最佳交叉验证AUC: {grid_search.best_score_:.4f}")

# 评估网格搜索模型
best_grid_model = grid_search.best_estimator_
y_pred_grid = best_grid_model.predict(X_test)
y_pred_proba_grid = best_grid_model.predict_proba(X_test)[:, 1]

grid_auc = roc_auc_score(y_test, y_pred_proba_grid)
grid_accuracy = np.mean(y_pred_grid == y_test)

print(f"网格搜索模型AUC: {grid_auc:.4f}")
print(f"网格搜索模型准确率: {grid_accuracy:.4f}")

# 随机搜索超参数调优 (更广的参数空间)
print("\n" + "="*50)
print("5. 随机搜索超参数调优")
print("="*50)

param_dist = {
    'n_estimators': randint(100, 500),
    'learning_rate': uniform(0.01, 0.3),
    'max_depth': randint(3, 10),
    'min_samples_split': randint(2, 20),
    'min_samples_leaf': randint(1, 10),
    'subsample': uniform(0.6, 0.4),
    'max_features': ['auto', 'sqrt', 'log2', None]
}

print("开始随机搜索...")
random_search = RandomizedSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_dist,
    n_iter=50,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1,
    random_state=42
)

random_search.fit(X_train, y_train)

print(f"最佳参数: {random_search.best_params_}")
print(f"最佳交叉验证AUC: {random_search.best_score_:.4f}")

# 评估随机搜索模型
best_random_model = random_search.best_estimator_
y_pred_random = best_random_model.predict(X_test)
y_pred_proba_random = best_random_model.predict_proba(X_test)[:, 1]

random_auc = roc_auc_score(y_test, y_pred_proba_random)
random_accuracy = np.mean(y_pred_random == y_test)

print(f"随机搜索模型AUC: {random_auc:.4f}")
print(f"随机搜索模型准确率: {random_accuracy:.4f}")

# 特征选择优化
print("\n" + "="*50)
print("6. 特征选择优化")
print("="*50)

# 使用递归特征消除
rfe = RFE(estimator=GradientBoostingClassifier(random_state=42), n_features_to_select=20)
rfe.fit(X_train, y_train)

# 获取选中的特征
selected_features = X.columns[rfe.support_]
print(f"选择的特征数量: {len(selected_features)}")
print("选择的特征:")
for feature in selected_features:
    print(f"  - {feature}")

# 使用选择的特征训练模型
X_train_selected = X_train[selected_features]
X_test_selected = X_test[selected_features]

selected_model = GradientBoostingClassifier(**random_search.best_params_, random_state=42)
selected_model.fit(X_train_selected, y_train)

y_pred_selected = selected_model.predict(X_test_selected)
y_pred_proba_selected = selected_model.predict_proba(X_test_selected)[:, 1]

selected_auc = roc_auc_score(y_test, y_pred_proba_selected)
selected_accuracy = np.mean(y_pred_selected == y_test)

print(f"特征选择模型AUC: {selected_auc:.4f}")
print(f"特征选择模型准确率: {selected_accuracy:.4f}")

# 模型比较
print("\n" + "="*50)
print("7. 优化模型比较")
print("="*50)

models_comparison = pd.DataFrame({
    'Model': ['Baseline', 'Grid Search', 'Random Search', 'Feature Selection'],
    'AUC': [baseline_auc, grid_auc, random_auc, selected_auc],
    'Accuracy': [baseline_accuracy, grid_accuracy, random_accuracy, selected_accuracy]
})

print(models_comparison.round(4))

# 选择最终模型
final_model_name = models_comparison.loc[models_comparison['AUC'].idxmax(), 'Model']
final_auc = models_comparison['AUC'].max()

print(f"\n最终选择模型: {final_model_name}")
print(f"最终AUC: {final_auc:.4f}")

# 保存最终模型
if final_model_name == 'Baseline':
    final_model = baseline_model
elif final_model_name == 'Grid Search':
    final_model = best_grid_model
elif final_model_name == 'Random Search':
    final_model = best_random_model
else:  # Feature Selection
    final_model = selected_model
    final_features = selected_features

import joblib
joblib.dump(final_model, 'final_optimized_model.pkl')
if final_model_name == 'Feature Selection':
    joblib.dump(final_features, 'selected_features.pkl')

print("已保存最终优化模型")

# 最终模型评估
print("\n" + "="*50)
print("8. 最终模型详细评估")
print("="*50)

if final_model_name == 'Feature Selection':
    y_pred_final = final_model.predict(X_test_selected)
    y_pred_proba_final = final_model.predict_proba(X_test_selected)[:, 1]
else:
    y_pred_final = final_model.predict(X_test)
    y_pred_proba_final = final_model.predict_proba(X_test)[:, 1]

final_auc = roc_auc_score(y_test, y_pred_proba_final)
final_accuracy = np.mean(y_pred_final == y_test)

print(f"最终模型AUC: {final_auc:.4f}")
print(f"最终模型准确率: {final_accuracy:.4f}")

print("\n分类报告:")
print(classification_report(y_test, y_pred_final, target_names=['good', 'bad']))

# 混淆矩阵
cm = confusion_matrix(y_test, y_pred_final)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['good', 'bad'], yticklabels=['good', 'bad'])
plt.title('最终模型混淆矩阵', fontweight='bold')
plt.xlabel('预测值')
plt.ylabel('真实值')
plt.tight_layout()
plt.savefig('final_model_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# ROC曲线
fpr, tpr, _ = roc_curve(y_test, y_pred_proba_final)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'最终模型 (AUC = {final_auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='随机猜测')
plt.xlabel('假阳性率')
plt.ylabel('真阳性率')
plt.title('最终模型ROC曲线', fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('final_model_roc_curve.png', dpi=300, bbox_inches='tight')
plt.show()

# 模型性能提升
improvement = ((final_auc - baseline_auc) / baseline_auc) * 100
print(f"\n模型性能提升: {improvement:.2f}%")

print("\n" + "="*50)
print("=== 模型优化完成！ ===")
print("="*50)
print("生成的文件:")
print("- feature_importance_baseline.png")
print("- final_model_confusion_matrix.png")
print("- final_model_roc_curve.png")
print("- final_optimized_model.pkl")
if final_model_name == 'Feature Selection':
    print("- selected_features.pkl")

print("\n优化总结:")
print(f"基线模型AUC: {baseline_auc:.4f}")
print(f"最终模型AUC: {final_auc:.4f}")
print(f"性能提升: {improvement:.2f}%")
print(f"使用方法: {final_model_name}")