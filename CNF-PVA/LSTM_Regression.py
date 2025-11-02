import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# 设置字体为SimHei以支持中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 读取数据
df = pd.read_excel('../Dataset/700_3(Tensile_Strength).xlsx')

# 2. 分离特征和目标
# X = df[['B_content', 'Si_content', 'P_content', 'N_content',
#         'Filler_content', 'Dissolution_time', 'Tensile_strength', 'Vertical_burning',
#         'Smoke_density']]
# y = df['LOI']

X = df[['B_content', 'Si_content', 'P_content', 'N_content',
        'Filler_content', 'Dissolution_time', 'LOI', 'Vertical_burning',
        'Smoke_density']]
y = df['Tensile_strength']

# 3. 数据归一化
scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_x.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1))

# 4. 划分训练集、验证集和测试集
X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)
X_valid, X_test, y_valid, y_test = train_test_split(X_temp, y_temp, test_size=0.8, random_state=42)

# 调整数据维度为三维：[样本数，时间步长/序列长度，特征数]
X_train = np.expand_dims(X_train, axis=1)
X_valid = np.expand_dims(X_valid, axis=1)
X_test = np.expand_dims(X_test, axis=1)

# 5. 构建LSTM模型
model = Sequential([
    LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2]), return_sequences=False),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1, activation='linear')
])

# 6. 编译模型
model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# 7. 训练模型
history = model.fit(X_train, y_train, validation_data=(X_valid, y_valid),
                    epochs=100, batch_size=32, verbose=1)

# 8. 模型评估
y_pred_scaled = model.predict(X_test)
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_test_original = scaler_y.inverse_transform(y_test)

# 保存测试集的实际值和预测值
test_predictions = pd.DataFrame({
    'actual': y_test_original.flatten(),
    'predicted': y_pred.flatten()
})
test_predictions.to_excel('../Predicted and True/test_predictions_lstm.xlsx', index=False)  # 保存为 excel 文件

# 保存训练集的实际值和预测值
y_train_original = scaler_y.inverse_transform(y_train)
y_train_pred = model.predict(X_train)
y_train_pred_original = scaler_y.inverse_transform(y_train_pred)

train_predictions = pd.DataFrame({
    'actual': y_train_original.flatten(),
    'predicted': y_train_pred_original.flatten()
})
train_predictions.to_excel('../Predicted and True/train_predictions_lstm.xlsx', index=False)  # 保存为 excel 文件

# 计算均方误差、均方根误差和决定系数
mse = mean_squared_error(y_test_original, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_original, y_pred)

print("\n测试集模型评估:")
print(f"均方误差 (MSE): {mse}")
print(f"均方根误差 (RMSE): {rmse}")
print(f"决定系数 (R²): {r2}")

# 9. 绘制训练损失曲线
plt.figure(figsize=(12, 6))
plt.plot(history.history['loss'], label='训练损失')
plt.plot(history.history['val_loss'], label='验证损失')
plt.xlabel('训练轮次')
plt.ylabel('损失值')
plt.title('训练与验证损失')
plt.legend()
plt.show()

# 10. 绘制预测值 vs 实际值
plt.figure(figsize=(6, 6))
plt.scatter(y_test_original, y_pred, alpha=0.6, color='g')
plt.plot([y_test_original.min(), y_test_original.max()], [y_test_original.min(), y_test_original.max()], 'r--')
plt.xlabel("实际值 (测试集)")
plt.ylabel("预测值 (测试集)")
plt.title("测试集实际值 vs 预测值")
# 添加 R² 值注释
plt.text(0.05, 0.95, f"$R^2$: {r2:.2f}", fontsize=12, transform=plt.gca().transAxes,
         bbox=dict(facecolor='white', alpha=0.5))
plt.show()

# 11. 计算 Pearson 相关系数并绘制热力图
correlation_matrix = X.corr()  # X 是特征 DataFrame
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Pearson 相关系数热力图')
plt.show()


# 12. 保存交叉验证结果
def cross_validate_lstm(X, y, n_splits=5):
    results = []
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    for fold, (train_index, test_index) in enumerate(kf.split(X, y)):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        # 归一化
        scaler_x = MinMaxScaler()
        X_train_scaled = scaler_x.fit_transform(X_train)
        X_test_scaled = scaler_x.transform(X_test)

        scaler_y = MinMaxScaler()
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1))
        y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1))

        # 调整数据维度
        X_train_3d = np.expand_dims(X_train_scaled, axis=1)
        X_test_3d = np.expand_dims(X_test_scaled, axis=1)

        # 构建并编译模型
        model = Sequential([
            LSTM(64, input_shape=(X_train_3d.shape[1], X_train_3d.shape[2]), return_sequences=False),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(1, activation='linear')
        ])
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])

        # 训练模型
        model.fit(X_train_3d, y_train_scaled, epochs=100, batch_size=32, verbose=0)

        # 预测
        y_train_pred_scaled = model.predict(X_train_3d)
        y_test_pred_scaled = model.predict(X_test_3d)

        # 反归一化
        y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled)
        y_test_pred = scaler_y.inverse_transform(y_test_pred_scaled)

        # 计算指标
        train_mse = mean_squared_error(y_train, y_train_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)

        results.append({
            'Fold': fold + 1,
            'Train MSE': train_mse,
            'Test MSE': test_mse,
            'Train R2': train_r2,
            'Test R2': test_r2
        })

    return pd.DataFrame(results)


# 转换 X 和 y 为 numpy 数组
X = df[['B_content', 'Si_content', 'P_content', 'N_content',
        'Filler_content', 'Dissolution_time', 'Tensile_strength', 'Vertical_burning',
        'Smoke_density']].values
y = df['LOI'].values

# 进行交叉验证并保存结果
cv_results = cross_validate_lstm(X, y, n_splits=5)
cv_results.to_excel('../CV Plot/cv_results_lstm(ts).xlsx', index=False)

print("\n交叉验证结果:")
print(cv_results)

# LSTM 专为处理时间序列数据设计，擅长捕捉数据中的长期依赖关系。
# 如语音识别、自然语言处理和事件序列分析。
# 深度学习模型需要较多的数据样本来有效训练，否则容易过拟合。
# 对计算资源需求高：训练时间较长，依赖 GPU 加速。
# 对短期变化不敏感：对于一些随机性较强的序列，表现可能不如其他方法。
