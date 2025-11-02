import pandas as pd
from bokeh.palettes import TolYlOrBr3
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_validate
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns  # 用于绘制相关性热力图
# import matplotlib
# matplotlib.use('Qt5Agg')

# 设置字体为SimHei以支持中文(SimHei黑体)
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False  # 防止坐标轴负号显示为方块

# 1. 读取数据
df = pd.read_excel('../Dataset/700_3(Tensile_Strength).xlsx')

# 2. 分离特征和目标
# x = df[['B_content', 'Si_content', 'P_content', 'N_content',
#         'Filler_content', 'Dissolution_time', 'Tensile_strength', 'Vertical_burning',
#         'Smoke_density']]
# y = df['LOI']

x = df[['B_content', 'Si_content', 'P_content', 'N_content',
        'Filler_content', 'Dissolution_time', 'LOI', 'Vertical_burning',
        'Smoke_density']]
y = df['Tensile_strength']

# 3. 划分训练集、验证集和测试集(训练集80%，零时集20%，再将测试集和训练集各分50%，即都为10%)
# 检查数据集大小
# print(f"总样本数:{x_scaled.shape[0]}")

x_train, x_temp, y_train, y_temp = train_test_split(x, y, test_size=0.2, random_state=42)
x_valid, x_test, y_valid, y_test = train_test_split(x_temp, y_temp, test_size=0.8, random_state=42)

print(f"训练集大小: {x_train.shape[0]} 行")
print(f"验证集大小: {x_valid.shape[0]} 行")
print(f"测试集大小: {x_test.shape[0]} 行")

# 4. 初始化随机森林回归模型
rf_model = RandomForestRegressor(random_state=42)

# 定义交叉验证参数
cv = 5  # 5折交叉验证
scoring = ['neg_mean_squared_error', 'r2']

# 进行交叉验证
cv_results = cross_validate(
    estimator=rf_model,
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
cv_results_df.to_excel('../CV Plot/cv_results_rf(ts).xlsx', index=False)

# 计算均值和标准差
cv_mean = cv_results_df.mean().round(4)
cv_std = cv_results_df.std().round(4)

# 将均值和标准差保存为单独的文件
cv_mean.to_excel('../CV Plot/cv_mean_rf(ts).xlsx', header=True)
cv_std.to_excel('../CV Plot/cv_std_rf(ts).xlsx', header=True)

print("交叉验证结果已保存到 cv_results_rf(ts).xlsx, cv_mean_rf(ts).xlsx 和 cv_std_rf(ts).xlsx 中")

# 5. 定义参数范围
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'bootstrap': [True, False]
}

# 6. 网格搜索
grid_search = GridSearchCV(estimator=rf_model, param_grid=param_grid, cv=5,
                           scoring='neg_mean_squared_error', verbose=2, n_jobs=-1)

print("开始网格搜索参数优化...")
grid_search.fit(x_train, y_train)

# 7. 输出最优参数
print("\n最佳参数:", grid_search.best_params_)

# 8. 用最佳参数训练模型
best_rf_model = RandomForestRegressor(**grid_search.best_params_, random_state=42)

# 训练模型
best_rf_model.fit(x_train, y_train)

# 9. 评估模型性能
y_pred = best_rf_model.predict(x_test)

# 计算均方误差、均方根误差和决定系数
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n测试集模型评估:")
print(f"均方误差 (MSE): {mse}")
print(f"均方根误差 (RMSE): {rmse}")
print(f"决定系数 (R²): {r2}")

# 训练随机森林模型
rf_model = RandomForestRegressor(**grid_search.best_params_)
rf_model.fit(x_train, y_train)

# 在训练集和测试集上进行预测
y_train_pred = rf_model.predict(x_train)
y_test_pred = rf_model.predict(x_test)

# 计算决定系数和均方根误差
r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)
rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))

print(f"训练集 - 决定系数 (R²): {r2_train}, 均方根误差 (RMSE): {rmse_train}")
print(f"测试集 - 决定系数 (R²): {r2_test}, 均方根误差 (RMSE): {rmse_test}")

# 绘制训练集散点图
plt.figure(figsize=(12, 6))

# 训练集散点图
plt.subplot(1, 2, 1)
plt.scatter(y_train, y_train_pred, alpha=0.6, color='b')
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--')
plt.xlabel("实际值 (训练集)")
plt.ylabel("预测值 (训练集)")
plt.title("训练集实际值 vs 预测值")
# plt.text(min(y_train), max(y_train), f'Train_R2: {r2_train:.2f}', fontsize=12)  # 添加测试集R²值到图中
plt.text(0.05, 0.95, f"$TrainR^2$: {r2_train:.2f}", fontsize=12, transform=plt.gca().transAxes,
         bbox=dict(facecolor='white', alpha=0.5))

# 测试集散点图
plt.subplot(1, 2, 2)
plt.scatter(y_test, y_test_pred, alpha=0.6, color='g')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("实际值 (测试集)")
plt.ylabel("预测值 (测试集)")
plt.title("测试集实际值 vs 预测值")
# plt.text(min(y_test), max(y_test), f'Test_R2: {r2:.2f}', fontsize=12)  # 添加测试集R²值到图中
plt.text(0.05, 0.95, f"$TestR^2$: {r2:.2f}", fontsize=12, transform=plt.gca().transAxes,
         bbox=dict(facecolor='white', alpha=0.5))

plt.tight_layout()
plt.show()

# 保存训练集和测试集的预测值和实际值
train_results = pd.DataFrame({'Actual': y_train, 'Predicted': y_train_pred})
train_results.to_excel('../Predicted and True/train_predictions_rf.xlsx', index=False)

test_results = pd.DataFrame({'Actual': y_test, 'Predicted': y_test_pred})
test_results.to_excel('../Predicted and True/test_predictions_rf.xlsx', index=False)

print("训练集和测试集的预测值与实际值已保存为 train_predictions_rf.xlsx 和 test_predictions_rf.xlsx")

# 10. 计算 Pearson 相关系数并绘制热力图
correlation_matrix = x.corr()  # 计算特征之间的相关系数
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Pearson 相关系数热力图')
plt.show()

# 随机森林是基于决策树的集成模型，能很好地拟合复杂的非线性关系。
# 随机森林对中小型数据集表现较好，尤其是当样本数量不是特别大时效果显著。
# 随机森林通过集成多个决策树的投票或平均，能够减少单一决策树对噪声的敏感性，适合含有噪声的数据。
# 鲁棒性好：对异常值和缺失值的容忍度高。
# 对高维稀疏数据效果较差。
# 难以处理时间序列等顺序依赖的数据。