# 信用风险预测项目

一个全面的机器学习项目，用于信用风险评估和预测。

## 📁 项目结构

```
credit risk/
├── data/                           # 数据集文件
│   ├── german_credit_data_original.csv
│   ├── processed_data_new.csv
│   └── feature_names_new.txt
├── models/                         # 训练好的模型
│   ├── final_optimized_model.pkl
│   ├── scaler_final.pkl
│   └── label_encoder_new.pkl
├── scripts/                        # 分析脚本
│   ├── eda_new_data_fast.py
│   ├── feature_engineering_new.py
│   ├── baseline_models.py
│   ├── model_optimization.py
│   └── business_insights.py
├── visualizations/                  # 图表和图形
│   ├── risk_distribution.png
│   ├── numeric_features_vs_risk.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   ├── roc_curve.png
│   ├── confusion_matrix.png
│   └── risk_score_distribution.png
└── reports/                        # 文档
    ├── final_report.md
    ├── credit_risk_analysis_plan.md
    └── CLAUDE.md
```

## 🎯 项目目标

开发一个信用风险预测模型，将贷款申请人分类为"良好"或"不良"信用风险，实现数据驱动的贷款决策。

## 📊 关键结果

- **最佳模型**: Gradient Boosting (AUC: 0.7803)
- **风险分布**: 70% 良好，30% 不良
- **关键风险因素**: 支票账户状态、月供能力
- **业务影响**: 保守模型，最小化风险敞口

## 🚀 快速开始

1. **数据探索**: 
   ```bash
   python scripts/eda_new_data_fast.py
   ```

2. **特征工程**:
   ```bash
   python scripts/feature_engineering_new.py
   ```

3. **模型训练**:
   ```bash
   python scripts/baseline_models.py
   ```

4. **模型优化**:
   ```bash
   python scripts/model_optimization.py
   ```

5. **业务洞察**:
   ```bash
   python scripts/business_insights.py
   ```

## 📈 模型性能

| 模型 | AUC | 准确率 |
|-------|-----|--------|
| Gradient Boosting | 0.7803 | 74.00% |
| Logistic Regression | 0.7714 | 76.33% |
| Random Forest | 0.7363 | 73.67% |
| XGBoost | 0.7362 | 74.67% |

## 🔧 核心特性

- **33个工程特征** 从原始10个特征生成
- **自动化预处理** 流水线
- **超参数优化** 使用网格搜索
- **业务影响分析** 和建议
- **生产就绪** 的模型文件

## 📋 技术要求

- Python 3.8+
- 库: pandas, numpy, scikit-learn, matplotlib, seaborn, xgboost

## 📊 可视化

项目包含7个关键可视化图表：
- 风险分布分析
- 特征重要性排名
- 模型性能对比
- ROC曲线和混淆矩阵
- 风险评分分布模式

## 📄 文档

- `reports/final_report.md`: 完整的项目文档
- `reports/credit_risk_analysis_plan.md`: 详细方法论
- `reports/CLAUDE.md`: 技术分析笔记

## 🤝 贡献

该项目已准备好投入生产部署，可以通过以下方式扩展：
- 实时API端点
- 自动化再训练流水线
- 高级特征工程
- 集成方法整合

---

**项目状态**: ✅ 完成，可投入生产使用