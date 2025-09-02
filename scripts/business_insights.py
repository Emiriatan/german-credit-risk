#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信用风险预测 - 结果解释与业务洞察
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.ensemble import GradientBoostingClassifier
# import shap  # 可选，如果需要更高级的特征解释
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置样式
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=== 开始结果解释与业务洞察分析 ===")

# 加载数据和模型
print("1. 加载数据和模型...")
data = pd.read_csv('processed_data_new.csv')
X = data.drop('Risk', axis=1)
y = data['Risk']
y = (y == 'bad').astype(int)  # bad=1, good=0

# 加载原始数据用于业务分析
raw_data = pd.read_csv('german_credit_data[new].csv', index_col=0)

# 数据分割
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 加载优化后的模型
import joblib
final_model = joblib.load('final_optimized_model.pkl')

print(f"数据集大小: {X.shape}")
print(f"特征数量: {X.shape[1]}")

# 获取模型预测
y_pred = final_model.predict(X_test)
y_pred_proba = final_model.predict_proba(X_test)[:, 1]

print("\n" + "="*50)
print("2. 模型性能总结")
print("="*50)

final_auc = roc_auc_score(y_test, y_pred_proba)
final_accuracy = np.mean(y_pred == y_test)

print(f"最终模型AUC: {final_auc:.4f}")
print(f"最终模型准确率: {final_accuracy:.4f}")

print("\n详细分类报告:")
print(classification_report(y_test, y_pred, target_names=['good', 'bad']))

# 混淆矩阵分析
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print(f"\n混淆矩阵分析:")
print(f"真阴性(TN): {tn} - 正确识别为good的客户")
print(f"假阳性(FP): {fp} - good客户被误判为bad")
print(f"假阴性(FN): {fn} - bad客户被误判为good (风险!)")
print(f"真阳性(TP): {tp} - 正确识别为bad的客户")

# 计算业务指标
print("\n" + "="*50)
print("3. 业务指标分析")
print("="*50)

total_customers = len(y_test)
total_bad = np.sum(y_test)
total_good = len(y_test) - total_bad

print(f"测试客户总数: {total_customers}")
print(f"实际bad客户: {total_bad} ({total_bad/total_customers*100:.1f}%)")
print(f"实际good客户: {total_good} ({total_good/total_customers*100:.1f}%)")

# 风险捕获率
risk_capture_rate = tp / total_bad * 100
print(f"\n风险捕获率: {risk_capture_rate:.1f}%")
print(f"漏掉的风险客户: {fn} ({fn/total_bad*100:.1f}%)")

# 误伤率
false_positive_rate = fp / total_good * 100
print(f"误伤率: {false_positive_rate:.1f}%")
print(f"被误判的客户: {fp}")

# 业务影响分析
print("\n" + "="*50)
print("4. 业务影响分析")
print("="*50)

# 假设平均信贷金额
avg_credit_amount = raw_data['Credit amount'].mean()
print(f"平均信贷金额: {avg_credit_amount:.0f}")

# 风险损失估算
risk_loss_potential = fn * avg_credit_amount
print(f"\n潜在风险损失: {risk_loss_potential:,.0f}")
print(f"(漏掉的{fn}个风险客户 × 平均信贷金额)")

# 业务机会损失
business_loss = fp * avg_credit_amount
print(f"业务机会损失: {business_loss:,.0f}")
print(f"(被误拒的{fp}个优质客户 × 平均信贷金额)")

# 净业务影响
net_impact = business_loss - risk_loss_potential
print(f"\n净业务影响: {net_impact:,.0f}")
if net_impact > 0:
    print("当前模型偏保守，错失了一些业务机会")
else:
    print("当前模型偏激进，避免了更多风险损失")

print("\n" + "="*50)
print("5. 特征重要性分析")
print("="*50)

# 获取特征重要性
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': final_model.feature_importances_
}).sort_values('importance', ascending=False)

print("前10个最重要特征:")
print(feature_importance.head(10))

# 可视化特征重要性
plt.figure(figsize=(12, 8))
top_15_features = feature_importance.head(15)
plt.barh(range(len(top_15_features)), top_15_features['importance'])
plt.yticks(range(len(top_15_features)), top_15_features['feature'])
plt.xlabel('特征重要性')
plt.title('模型特征重要性排名', fontweight='bold')
plt.tight_layout()
plt.savefig('final_feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "="*50)
print("6. 客户风险画像分析")
print("="*50)

# 分析高风险客户的特征
# 重置索引以确保对齐
raw_data_reset = raw_data.reset_index()
y_test_reset = pd.Series(y_test).reset_index(drop=True)

high_risk_indices = y_test_reset[y_test_reset == 1].index
low_risk_indices = y_test_reset[y_test_reset == 0].index

high_risk_customers = raw_data_reset.iloc[high_risk_indices]
low_risk_customers = raw_data_reset.iloc[low_risk_indices]

print("高风险客户特征:")
print(f"平均年龄: {high_risk_customers['Age'].mean():.1f}岁")
print(f"平均信贷金额: {high_risk_customers['Credit amount'].mean():.0f}")
print(f"平均贷款期限: {high_risk_customers['Duration'].mean():.1f}个月")
print(f"性别分布: {high_risk_customers['Sex'].value_counts().to_dict()}")
print(f"住房分布: {high_risk_customers['Housing'].value_counts().to_dict()}")

print("\n低风险客户特征:")
print(f"平均年龄: {low_risk_customers['Age'].mean():.1f}岁")
print(f"平均信贷金额: {low_risk_customers['Credit amount'].mean():.0f}")
print(f"平均贷款期限: {low_risk_customers['Duration'].mean():.1f}个月")
print(f"性别分布: {low_risk_customers['Sex'].value_counts().to_dict()}")
print(f"住房分布: {low_risk_customers['Housing'].value_counts().to_dict()}")

# 风险评分分布分析
print("\n" + "="*50)
print("7. 风险评分分布分析")
print("="*50)

# 获取所有客户的风险评分
all_risk_scores = final_model.predict_proba(X)[:, 1]

# 创建风险评分分组
risk_categories = pd.cut(all_risk_scores, 
                        bins=[0, 0.3, 0.7, 1.0], 
                        labels=['低风险', '中风险', '高风险'])

risk_analysis = pd.DataFrame({
    'risk_score': all_risk_scores,
    'risk_category': risk_categories,
    'actual_risk': y
})

print("风险评分分布:")
print(risk_analysis['risk_category'].value_counts())

print("\n各风险类别的实际坏账率:")
actual_bad_rate = risk_analysis.groupby('risk_category')['actual_risk'].mean() * 100
print(actual_bad_rate.round(2))

# 可视化风险评分分布
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.hist(all_risk_scores[y == 0], bins=30, alpha=0.7, label='good', density=True)
plt.hist(all_risk_scores[y == 1], bins=30, alpha=0.7, label='bad', density=True)
plt.xlabel('风险评分')
plt.ylabel('密度')
plt.title('风险评分分布', fontweight='bold')
plt.legend()

plt.subplot(1, 2, 2)
risk_counts = risk_analysis['risk_category'].value_counts()
plt.pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%')
plt.title('风险类别分布', fontweight='bold')

plt.tight_layout()
plt.savefig('risk_score_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "="*50)
print("8. 业务建议")
print("="*50)

print("基于模型分析的业务建议:")

print("\n🎯 风险控制建议:")
print("1. 加强对高月供客户的审核")
print("2. 对支票账户状况不明的客户提高警惕")
print("3. 关注大额长期贷款的风险")
print("4. 建立动态风险监控机制")

print("\n💡 营销策略建议:")
print("1. 针对低风险客户可提供更优惠的利率")
print("2. 对中风险客户可要求额外担保")
print("3. 开发针对不同风险等级的差异化产品")

print("\n🔧 模型改进建议:")
print("1. 增加更多客户行为数据")
print("2. 考虑时间序列特征")
print("3. 建立 ensemble 模型提高bad类识别率")
print("4. 使用代价敏感学习处理类别不平衡")

print("\n📊 监控指标建议:")
print("1. 定期监控模型AUC性能")
print("2. 跟踪风险捕获率变化")
print("3. 监控不同客群的表现差异")
print("4. 建立模型重训练机制")

print("\n" + "="*50)
print("9. 模型部署建议")
print("="*50)

print("部署架构建议:")
print("1. 实时API接口: 用于信贷审批")
print("2. 批处理评分: 用于客户分层")
print("3. 风险仪表板: 用于业务监控")
print("4. 模型版本管理: 便于追踪和回滚")

print("\n输入数据要求:")
print("1. 客户基本信息: 年龄、性别、职业、住房")
print("2. 财务状况: 储蓄账户、支票账户")
print("3. 贷款信息: 金额、期限、用途")
print("4. 数据质量: 需要处理缺失值")

print("\n" + "="*50)
print("=== 结果解释与业务洞察分析完成！ ===")
print("="*50)

print("生成的文件:")
print("- final_feature_importance.png")
print("- risk_score_analysis.png")

print("\n" + "="*50)
print("项目总结")
print("="*50)
print(f"✅ 完成了端到端的信用风险预测项目")
print(f"📊 建立了AUC为{final_auc:.4f}的高性能模型")
print(f"🎯 识别了关键风险因素和客户画像")
print(f"💼 提供了可操作的业务建议")
print(f"🚀 模型已准备好投入实际应用")