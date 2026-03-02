# coding: utf-8

# 基础数据处理
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt

# 信号分解
from PyEMD import CEEMDAN
import ewtpy

# 深度学习
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, GRU, Dense, Input, Conv1D,MaxPooling1D, BatchNormalization, Activation, Add, GlobalAveragePooling1D, Embedding, MultiHeadAttention, LayerNormalization, Dropout, GlobalMaxPooling1D,concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# 机器学习
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 系统
import warnings
warnings.filterwarnings("ignore")

# ==================== 基础工具函数 ====================
# 将一维时间序列转换为监督学习格式的滑动窗口数据
def createXy(data, look_back=1, forecast_steps=1):
    """
    参数：
      data: 一维数组，形状 (n,)
      look_back: 输入窗口大小（历史时间步数）
      forecast_steps: 预测未来步数（默认为1，即单步预测）
    返回：
      X: 输入数据，形状 (n - look_back - forecast_steps + 1, look_back)
      y: 输出数据，形状 (n - look_back - forecast_steps + 1, forecast_steps)
    """
    X, y = [], []
    for i in range(len(data) - look_back - forecast_steps + 1):
        X.append(data[i:i+look_back])
        y.append(data[i+look_back:i+look_back+forecast_steps])
    return np.array(X), np.array(y)

# 划分训练验证测试集
def get_train_val_test(X, y):
    """  
    参数：
        X: 输入特征数组，形状为 (n_samples, n_features)
        y: 输出标签数组，形状为 (n_samples, forecast_steps)
        
    返回：
        X_train, X_val, X_test, y_train, y_val, y_test，都是二维数组
    """   
    n_samples = len(X)
    # 计算划分索引
    train_end = int(n_samples * 0.6)       
    val_end = train_end + int(n_samples * 0.2)  # 20% 验证
    # 剩余部分为测试集（
    # 划分数据集
    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]
    return X_train, X_val, X_test, y_train, y_val, y_test


##  CEEMDAN-EWT-CNN-LSTM Sequential Model（非重构方式)
def ceemdan_ewt_cnn_lstm_se(datass, look_back):
    # 1. 数据提取
    series = datass.iloc[:, 1].values
    
    # 2. CEEMDAN 分解
    emd = CEEMDAN(epsilon=0.05)
    emd.noise_seed(12345)
    imfs = emd(series)
    imfs_df = pd.DataFrame(imfs.T)
    
    # 3. EWT 分解第一个 IMF（非重构方式）
    imf1 = imfs_df.iloc[:, 0].values
    ewt_result, mfb, boundaries = ewtpy.EWT1D(imf1, N=3)
    ewt_df = pd.DataFrame(ewt_result)
    
    # 4. 创建所有分量：EWT分解的3个分量 + 其他IMFs
    all_components = pd.concat([ewt_df, imfs_df.iloc[:, 1:]], axis=1, ignore_index=True)
    
    # 5. 对各分量进行CNN-GRU串行预测
    pred_test = []
    for idx in range(all_components.shape[1]):
        component = all_components.iloc[:, idx].values
        
        # 划分数据集
        X, y = createXy(component, look_back)
        X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
        
        # 标准化
        sc_X = StandardScaler()
        sc_y = StandardScaler()
        X_train_scaled = sc_X.fit_transform(X_train)
        y_train_scaled = sc_y.fit_transform(y_train)
        X_val_scaled = sc_X.transform(X_val)
        y_val_scaled = sc_y.transform(y_val)
        X_test_scaled = sc_X.transform(X_test)
        y_test_scaled = sc_y.transform(y_test)
        
        # 调整输入形状
        X_train_reshaped = X_train_scaled.reshape(X_train_scaled.shape[0], look_back, 1)
        X_val_reshaped = X_val_scaled.reshape(X_val_scaled.shape[0], look_back, 1)
        X_test_reshaped = X_test_scaled.reshape(X_test_scaled.shape[0], look_back, 1)

        np.random.seed(1234)
        tf.random.set_seed(1234)      
    
        # 构建CNN-GRU串行模型
        model = Sequential()
        model.add(Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(look_back, 1)))
        model.add(MaxPooling1D(pool_size=2))
        model.add(Conv1D(filters=32, kernel_size=3, activation='relu'))
        model.add(MaxPooling1D(pool_size=2))
        model.add(LSTM(128, activation='relu'))
        model.add(Dense(64, activation='relu'))
        model.add(Dense(1))
        
        optimizer = Adam(learning_rate=0.001)
        model.compile(loss='mse', optimizer=optimizer)

        # 训练模型
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        history = model.fit(
            X_train_reshaped, y_train_scaled.flatten(),
            epochs=100,
            batch_size=64,
            validation_data=(X_val_reshaped, y_val_scaled.flatten()),
            callbacks=[early_stop],
            verbose=0
        )

        # 预测并逆标准化
        y_pred = model.predict(X_test_reshaped, verbose=0)
        y_pred = y_pred.reshape(-1, 1)
        y_pred = sc_y.inverse_transform(y_pred)
        pred_test.append(y_pred) 
        
    # 6. 合并各分量预测结果
    pred_test = np.array(pred_test)
    y_pred_test = np.sum(np.hstack(pred_test), axis=1)
    y_pred_test = y_pred_test.reshape(-1, 1)
    
    # 7. 评估
    X, y = createXy(series, look_back)
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca



##  CEEMDAN-EWT-CNN-LSTM Parallel Model（非重构方式)
def ceemdan_ewt_cnn_lstm_pa(datass, look_back):
    # 1. 数据提取
    series = datass.iloc[:, 1].values
    
    # 2. CEEMDAN 分解
    emd = CEEMDAN(epsilon=0.05)
    emd.noise_seed(12345)
    imfs = emd(series)
    imfs_df = pd.DataFrame(imfs.T)
    
    # 3. EWT 分解第一个 IMF（非重构方式）
    imf1 = imfs_df.iloc[:, 0].values
    ewt_result, mfb, boundaries = ewtpy.EWT1D(imf1, N=3)
    ewt_df = pd.DataFrame(ewt_result)
    
    # 4. 创建所有分量：EWT分解的3个分量 + 其他IMFs
    all_components = pd.concat([ewt_df, imfs_df.iloc[:, 1:]], axis=1, ignore_index=True)
    
    # 5. 对各分量进行CNN-GRU并行预测
    pred_test = []
    for idx in range(all_components.shape[1]):
        component = all_components.iloc[:, idx].values
        
        # 划分数据集
        X, y = createXy(component, look_back)
        X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
        
        # 标准化
        sc_X = StandardScaler()
        sc_y = StandardScaler()
        X_train_scaled = sc_X.fit_transform(X_train)
        y_train_scaled = sc_y.fit_transform(y_train)
        X_val_scaled = sc_X.transform(X_val)
        y_val_scaled = sc_y.transform(y_val)
        X_test_scaled = sc_X.transform(X_test)
        y_test_scaled = sc_y.transform(y_test)
        
        # 调整输入形状
        X_train_reshaped = X_train_scaled.reshape(X_train_scaled.shape[0], look_back, 1)
        X_val_reshaped = X_val_scaled.reshape(X_val_scaled.shape[0], look_back, 1)
        X_test_reshaped = X_test_scaled.reshape(X_test_scaled.shape[0], look_back, 1)

        np.random.seed(1234)
        tf.random.set_seed(1234)      
    
        # 构建CNN-GRU并行模型
        input_layer = Input(shape=(look_back, 1))
        
        # CNN分支 - 提取空间特征
        cnn_branch = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(input_layer)
        cnn_branch = MaxPooling1D(pool_size=2)(cnn_branch)
        cnn_branch = Conv1D(filters=32, kernel_size=3, activation='relu', padding='same')(cnn_branch)
        cnn_branch = MaxPooling1D(pool_size=2)(cnn_branch)
        # ✅ 修改：使用GlobalMaxPooling1D替代Flatten
        cnn_branch = GlobalMaxPooling1D()(cnn_branch)
        # ✅ 新增：空间特征进一步处理
        cnn_branch = Dense(64, activation='relu', name='cnn_spatial_features')(cnn_branch)

        # GRU分支 - 提取时间特征
        # ✅ 修改：使用两层GRU更好提取时间特征
        gru_branch = LSTM(128, activation='relu', return_sequences=True)(input_layer)
        gru_branch = LSTM(64, activation='relu', return_sequences=False)(gru_branch)
        # ✅ 新增：时间特征进一步处理
        gru_branch = Dense(32, activation='relu', name='gru_temporal_features')(gru_branch)

        # ✅ 修改：明确命名特征合并
        combined_features = concatenate([cnn_branch, gru_branch], name='combined_spatiotemporal_features')

        # ✅ 新增：共同处理层
        shared_dense = Dense(128, activation='relu')(combined_features)
        shared_dense = Dense(64, activation='relu')(shared_dense)
        shared_dense = Dense(32, activation='relu')(shared_dense)
        
        # 输出层
        dense1 = Dense(64, activation='relu')(combined_features)
        dense2 = Dense(32, activation='relu')(dense1)
        output = Dense(1)(dense2)
        
        model = Model(inputs=input_layer, outputs=output)
        optimizer = Adam(learning_rate=0.001)
        model.compile(loss='mse', optimizer=optimizer)

        # 训练模型
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        history = model.fit(
            X_train_reshaped, y_train_scaled.flatten(),
            epochs=100,
            batch_size=64,
            validation_data=(X_val_reshaped, y_val_scaled.flatten()),
            callbacks=[early_stop],
            verbose=0
        )

        # 预测并逆标准化
        y_pred = model.predict(X_test_reshaped, verbose=0)
        y_pred = y_pred.reshape(-1, 1)
        y_pred = sc_y.inverse_transform(y_pred)
        pred_test.append(y_pred) 
        
    # 6. 合并各分量预测结果
    pred_test = np.array(pred_test)
    y_pred_test = np.sum(np.hstack(pred_test), axis=1)
    y_pred_test = y_pred_test.reshape(-1, 1)
    
    # 7. 评估
    X, y = createXy(series, look_back)
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca



##  CEEMDAN-EWT-CNN-GRU Sequential Model（非重构方式)
def ceemdan_ewt_cnn_gru_se(datass, look_back):
    # 1. 数据提取
    series = datass.iloc[:, 1].values
    
    # 2. CEEMDAN 分解
    emd = CEEMDAN(epsilon=0.05)
    emd.noise_seed(12345)
    imfs = emd(series)
    imfs_df = pd.DataFrame(imfs.T)
    
    # 3. EWT 分解第一个 IMF（非重构方式）
    imf1 = imfs_df.iloc[:, 0].values
    ewt_result, mfb, boundaries = ewtpy.EWT1D(imf1, N=3)
    ewt_df = pd.DataFrame(ewt_result)
    
    # 4. 创建所有分量：EWT分解的3个分量 + 其他IMFs
    all_components = pd.concat([ewt_df, imfs_df.iloc[:, 1:]], axis=1, ignore_index=True)
    
    # 5. 对各分量进行CNN-GRU串行预测
    pred_test = []
    for idx in range(all_components.shape[1]):
        component = all_components.iloc[:, idx].values
        
        # 划分数据集
        X, y = createXy(component, look_back)
        X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
        
        # 标准化
        sc_X = StandardScaler()
        sc_y = StandardScaler()
        X_train_scaled = sc_X.fit_transform(X_train)
        y_train_scaled = sc_y.fit_transform(y_train)
        X_val_scaled = sc_X.transform(X_val)
        y_val_scaled = sc_y.transform(y_val)
        X_test_scaled = sc_X.transform(X_test)
        y_test_scaled = sc_y.transform(y_test)
        
        # 调整输入形状
        X_train_reshaped = X_train_scaled.reshape(X_train_scaled.shape[0], look_back, 1)
        X_val_reshaped = X_val_scaled.reshape(X_val_scaled.shape[0], look_back, 1)
        X_test_reshaped = X_test_scaled.reshape(X_test_scaled.shape[0], look_back, 1)

        np.random.seed(1234)
        tf.random.set_seed(1234)      
    
        # 构建CNN-GRU串行模型
        model = Sequential()
        model.add(Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(look_back, 1)))
        model.add(MaxPooling1D(pool_size=2))
        model.add(Conv1D(filters=32, kernel_size=3, activation='relu'))
        model.add(MaxPooling1D(pool_size=2))
        model.add(GRU(128, activation='relu'))
        model.add(Dense(64, activation='relu'))
        model.add(Dense(1))
        
        optimizer = Adam(learning_rate=0.001)
        model.compile(loss='mse', optimizer=optimizer)

        # 训练模型
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        history = model.fit(
            X_train_reshaped, y_train_scaled.flatten(),
            epochs=100,
            batch_size=64,
            validation_data=(X_val_reshaped, y_val_scaled.flatten()),
            callbacks=[early_stop],
            verbose=0
        )

        # 预测并逆标准化
        y_pred = model.predict(X_test_reshaped, verbose=0)
        y_pred = y_pred.reshape(-1, 1)
        y_pred = sc_y.inverse_transform(y_pred)
        pred_test.append(y_pred) 
        
    # 6. 合并各分量预测结果
    pred_test = np.array(pred_test)
    y_pred_test = np.sum(np.hstack(pred_test), axis=1)
    y_pred_test = y_pred_test.reshape(-1, 1)
    
    # 7. 评估
    X, y = createXy(series, look_back)
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca



##  CEEMDAN-EWT-CNN-GRU Parallel Model（非重构方式)
def ceemdan_ewt_cnn_gru_pa(datass, look_back):
    # 1. 数据提取
    series = datass.iloc[:, 1].values
    
    # 2. CEEMDAN 分解
    emd = CEEMDAN(epsilon=0.05)
    emd.noise_seed(12345)
    imfs = emd(series)
    imfs_df = pd.DataFrame(imfs.T)
    
    # 3. EWT 分解第一个 IMF（非重构方式）
    imf1 = imfs_df.iloc[:, 0].values
    ewt_result1, mfb1, boundaries1 = ewtpy.EWT1D(imf1, N=3)
    ewt_df1 = pd.DataFrame(ewt_result1)

    imf2 = imfs_df.iloc[:, 1].values   #imf2是一维数组
    ewt_result2,  mfb2 ,boundaries2 = ewtpy.EWT1D(imf2, N =3)  #imf1 自适应地分解为 3 个分量
    ewt_df2 = pd.DataFrame(ewt_result2)    
    
    # 4. 创建所有分量
    all_components = pd.concat([ewt_df1,ewt_df2, imfs_df.iloc[:, 2:]], axis=1, ignore_index=True)
    
    # 5. 对各分量进行CNN-GRU并行预测
    pred_test = []
    for idx in range(all_components.shape[1]):
        component = all_components.iloc[:, idx].values
        
        # 划分数据集
        X, y = createXy(component, look_back)
        X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
        
        # 标准化
        sc_X = StandardScaler()
        sc_y = StandardScaler()
        X_train_scaled = sc_X.fit_transform(X_train)
        y_train_scaled = sc_y.fit_transform(y_train)
        X_val_scaled = sc_X.transform(X_val)
        y_val_scaled = sc_y.transform(y_val)
        X_test_scaled = sc_X.transform(X_test)
        y_test_scaled = sc_y.transform(y_test)
        
        # 调整输入形状
        X_train_reshaped = X_train_scaled.reshape(X_train_scaled.shape[0], look_back, 1)
        X_val_reshaped = X_val_scaled.reshape(X_val_scaled.shape[0], look_back, 1)
        X_test_reshaped = X_test_scaled.reshape(X_test_scaled.shape[0], look_back, 1)

        np.random.seed(1234)
        tf.random.set_seed(1234)      
    
        # 定义CNN-GRU并行模型
        input_layer = Input(shape=(look_back, 1))   # 假设look_back=14,单样本形状(14, 1)
        
        # CNN分支 - CNN + Flatten + Dense 提取空间特征
        cnn_branch = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(input_layer)   # 卷积提取空间特征（14,64）64个滤波器
        cnn_branch = MaxPooling1D(pool_size=2)(cnn_branch)  #池化降维(7, 64)时间维度减半
        cnn_branch = Conv1D(filters=32, kernel_size=3, activation='relu', padding='same')(cnn_branch)  #(7, 32)
#         cnn_branch = MaxPooling1D(pool_size=2)(cnn_branch) #(3, 32)7÷2=3.5向下取整
        cnn_branch = GlobalMaxPooling1D()(cnn_branch)  #← 改成GlobalMaxPooling1D(64,)就是1×32
#         cnn_branch = Flatten()(cnn_branch)  # 展平特征向量(448,)  ← 改成Flatten   7×64
        cnn_branch = Dense(64, activation='relu', name='cnn_spatial_features')(cnn_branch)  #(64,)64个空间特征值

        # GRU分支 - 提取时间特征
        gru_branch = GRU(128, activation='relu', return_sequences=True)(input_layer)  # (14, 128) 14个时间步，每个时间步128个特征
        gru_branch = GRU(64, activation='relu', return_sequences=False)(gru_branch)  #(64,) 只保留最后时间步的64维隐藏状态
        gru_branch = Dense(32, activation='relu', name='gru_temporal_features')(gru_branch)  #(32,)  32个时序特征值

        # 特征合并
        combined_features = concatenate([cnn_branch, gru_branch], name='combined_spatiotemporal_features')  #(96,)

        # 共同处理层
        shared_dense = Dense(128, activation='relu')(combined_features) #(128,)       ← 特征扩展和变换
        shared_dense = Dense(64, activation='relu')(shared_dense) #(64,)        ← 特征压缩和精炼
        shared_dense = Dense(32, activation='relu')(shared_dense) #(32,)        ← 最终高级特征
        
        # 输出层
        output = Dense(1)(shared_dense)   #(1,)  
        
        # 创建模型
        model = Model(inputs=input_layer, outputs=output)
        optimizer = Adam(learning_rate=0.001)
        model.compile(loss='mse', optimizer=optimizer)

        # 训练模型
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        history = model.fit(
            X_train_reshaped, y_train_scaled.flatten(),
            epochs=100,
            batch_size=64,
            validation_data=(X_val_reshaped, y_val_scaled.flatten()),
            callbacks=[early_stop],
            verbose=0
        )

        # 预测并逆标准化
        y_pred = model.predict(X_test_reshaped, verbose=0)
        y_pred = y_pred.reshape(-1, 1)
        y_pred = sc_y.inverse_transform(y_pred)
        pred_test.append(y_pred) 
        
    # 6. 合并各分量预测结果
    pred_test = np.array(pred_test)
    y_pred_test = np.sum(np.hstack(pred_test), axis=1)
    y_pred_test = y_pred_test.reshape(-1, 1)
    
    # 7. 评估
    X, y = createXy(series, look_back)
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca