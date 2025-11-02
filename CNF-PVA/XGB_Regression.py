import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_validate
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor

from Regression_algorithm.RF_regression import r2_train

# 设置字体为SimHei以支持中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 读取数据
df = pd.read_excel('../Dataset/700.xlsx')

# 2. 分离特征和目标
x = df[['B_content', 'Si_content', 'P_content', 'N_content',
'Filler_content', 'Dissolution_time', 'Tensile_strength', 'Vertical_burning',
       'Smoke_density']]
y = df['LOI']

# x = df[['B_content', 'Si_content', 'P_content', 'N_content',
#         'Filler_content', 'Dissolution_time', 'LOI', 'Vertical_burning',
#         'Smoke_density']]
# y = df['Tensile_strength']


# x = df[['B_content', 'Si_content', 'P_content', 'N_content',
#         'Filler_content', 'Dissolution_time', 'Tensile_strength']]
# y = df['LOI']


# x = df[['B_content', 'Si_content', 'P_content', 'N_content',
#       'Filler_content', 'Dissolution_time', 'LOI', 'Vertical_burning',
#       'Smoke_density']]
# y = df['Tensile_strength']

# x = df[['B', 'Si', 'P', 'N','Filler', 'Hours', 'TS', 'VB','DS']]
# y = df['LOI']

# 3. 划分训练集、验证集和测试集
x_train, x_temp, y_train, y_temp = train_test_split(x, y, test_size=0.2, random_state=42)
x_valid, x_test, y_valid, y_test = train_test_split(x_temp, y_temp, test_size=0.8, random_state=42)

print(f"训练集大小: {x_train.shape[0]} 行")
print(f"验证集大小: {x_valid.shape[0]} 行")
print(f"测试集大小: {x_test.shape[0]} 行")

# 4. 初始化XGBoost模型
xgb_model = XGBRegressor(objective='reg:squarederror', random_state=42)

# 定义交叉验证参数
cv = 5  # 5折交叉验证
scoring = ['neg_mean_squared_error', 'r2']

# 进行交叉验证
cv_results = cross_validate(
    estimator=xgb_model,
    X=x_train,
    y=y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=True  # 返回训练集上的得分
)

# 提取交叉验证结果
train_mse = -cv_results['train_neg_mean_squared_error']  # 转换为正 MSE
test_mse = -cv_results['test_neg_mean_squared_error']
train_r2 = cv_results['train_r2']
test_r2 = cv_results['test_r2']

# 打印交叉验证结果
print("\n交叉验证结果:")
print(f"训练集 MSE: {train_mse}")
print(f"测试集 MSE: {test_mse}")
print(f"训练集 R²: {train_r2}")
print(f"测试集 R²: {test_r2}")

# 保存交叉验证结果到 CSV 文件
# 创建 DataFrame
cv_results_df = pd.DataFrame({
    'Train MSE (折)': list(range(1, cv + 1)),
    'Train MSE': train_mse,
    'Test MSE': test_mse,
    'Train R²': train_r2,
    'Test R²': test_r2
})

# 保存到指定路径
cv_results_df.to_excel('../CV Plot/cv_results_xgb.xlsx', index=False)

# 计算均值和标准差
cv_mean = cv_results_df.mean().round(4)
cv_std = cv_results_df.std().round(4)

# 将均值和标准差保存为单独的文件
cv_mean.to_excel('../CV Plot/cv_mean_xgb.xlsx', header=True)
cv_std.to_excel('../CV Plot/cv_std_xgb.xlsx', header=True)

print("交叉验证结果已保存到 cv_results_xgb.xlsx, cv_mean_xgb.xlsx 和 cv_std_xgb.xlsx 中")

# 5. 定义参数范围
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'reg_alpha': [0, 0.1, 1.0],
    'reg_lambda': [1.0, 2.0, 5.0]
}

# 6. 网格搜索
grid_search = GridSearchCV(estimator=xgb_model, param_grid=param_grid, cv=5,
                           scoring='neg_mean_squared_error', verbose=2, n_jobs=-1)

print("开始网格搜索参数优化...")
grid_search.fit(x_train, y_train)

# 7. 输出最优参数
print("\n最佳参数:", grid_search.best_params_)

# 8. 用最佳参数训练模型
best_xgb_model = XGBRegressor(**grid_search.best_params_, random_state=42)
best_xgb_model.fit(x_train, y_train)

# 9. 评估模型性能
y_pred = best_xgb_model.predict(x_test)

# 计算均方误差、均方根误差和决定系数
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred) # r2默认是test

print("\n测试集模型评估:")
print(f"均方误差 (MSE): {mse}")
print(f"均方根误差 (RMSE): {rmse}")
print(f"训练集决定系数 (R²): {r2_train}")
print(f"决定系数 (R²): {r2}")

# 10. 绘制训练集和测试集散点图
y_train_pred = best_xgb_model.predict(x_train)

plt.figure(figsize=(12, 6))

# 训练集散点图
plt.subplot(1, 2, 1)
plt.scatter(y_train, y_train_pred, alpha=0.6, color='b')
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--')
plt.xlabel("实际值 (训练集)")
plt.ylabel("预测值 (训练集)")
plt.title("训练集实际值 vs 预测值")
plt.text(0.05, 0.95, f"$TrainR^2$: {r2_score(y_train, y_train_pred):.2f}", fontsize=12, transform=plt.gca().transAxes,
         bbox=dict(facecolor='white', alpha=0.5))

# 测试集散点图
plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred, alpha=0.6, color='g')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("实际值 (测试集)")
plt.ylabel("预测值 (测试集)")
plt.title("测试集实际值 vs 预测值")
plt.text(0.05, 0.95, f"$TestR^2$: {r2:.2f}", fontsize=12, transform=plt.gca().transAxes,
         bbox=dict(facecolor='white', alpha=0.5))

plt.tight_layout()
plt.show()

# 保存训练集和测试集的预测值和实际值
train_results = pd.DataFrame({'Actual': y_train, 'Predicted': y_train_pred})
train_results.to_excel('../Predicted and True/Train_XGB_TS.xlsx', index=False)

test_results = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
test_results.to_excel('../Predicted and True/Test_XGB_TS.xlsx', index=False)

print("训练集和测试集的预测值与实际值已保存为 Train_XGB_TS.xlsx 和 Test_XGB_TS.xlsx")

# 11. 计算 Pearson 相关系数并绘制热力图
# 将目标列 y 加入到特征列 x 中
# data_with_target = pd.concat([x, y], axis=1)
data_with_target = pd.concat([x.drop(['Vertical_burning', 'Smoke_density'], axis=1), y], axis=1)
correlation_matrix = data_with_target.corr()  # 计算特征之间的相关系数

# 调整字体大小
plt.figure(figsize=(15, 12))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5,
            annot_kws={
                "size": 20, #字号
                "fontfamily": "Arial", #字体
                "weight": "bold" #加粗
            },  # 调整热力图中数值的字体大小

            cbar_kws={"shrink": 0.8},# 调整颜色条的大小
            vmin = -0.75, #设置颜色条最小值
            vmax= 1) #设置颜色条最大值

# 获取当前轴
ax = plt.gca()

# 2. 获取 colorbar 对象
cbar = ax.collections[0].colorbar

# 3. 设置 colorbar 刻度标签的字体、字号、加粗
cbar.ax.tick_params(
    labelsize=20,                        # 字号
    labelcolor='black'                   # 颜色（可选）
)

# 4. 显式指定字体族和加粗
for l in cbar.ax.get_yticklabels():
    l.set_fontfamily("Arial")
    l.set_weight("bold")

# 创建简写标签
short_labels = {
    'B_content': 'B',
    'Si_content': 'Si',
    'P_content': 'P',
    'N_content': 'N',
    'Filler_content': 'Filler',
    'Dissolution_time': 'Td',
    'Tensile_strength': 'Ts',
    'LOI': 'LOI'
}

pad=20  # 增加标题与图的间距

# 应用简写标签
ax.set_xticklabels([short_labels.get(label.get_text(), label.get_text()) for label in ax.get_xticklabels()])
ax.set_yticklabels([short_labels.get(label.get_text(), label.get_text()) for label in ax.get_yticklabels()])

# 设置所有 x 轴和 y 轴标签的字体大小
ax.set_xticklabels(ax.get_xticklabels(), fontsize=20)
ax.set_yticklabels(ax.get_yticklabels(), fontsize=20)

# 单独设置第 6 个特征名称的字体大小（索引为 5）
ax.set_xticklabels([label.get_text() if i != 5 else label.get_text() for i, label in enumerate(ax.get_xticklabels())], fontsize=20)
ax.set_yticklabels([label.get_text() if i != 5 else label.get_text() for i, label in enumerate(ax.get_yticklabels())], fontsize=20)

# 调整标题字体大小
plt.title('Pearson correlation coefficient heat map', fontsize=25)

plt.show()


# XGBoost 在样本量大、特征维度多的情况下表现出色，且计算效率高。
# 在需要较高预测精度的任务中，XGBoost 往往能提供非常好的表现
# 内置处理缺失值的能力，能自动选择最优分裂点。
# 支持多种正则化（L1 和 L2），能够减少过拟合。
# 调参较为复杂：需要对学习率、树的深度等多个参数进行调整。
# 不适合时间序列预测：需要额外处理数据的时序特性（如添加滞后特征）。