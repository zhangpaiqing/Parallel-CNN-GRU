#!/usr/bin/env python
# coding: utf-8

import os 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from math import sqrt

from PyEMD import CEEMDAN
import ewtpy

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, GRU, Dense, Input, Conv1D, BatchNormalization, Activation, Add, GlobalAveragePooling1D, Embedding, MultiHeadAttention, LayerNormalization, Dropout,GlobalMaxPooling1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error,r2_score

import warnings
warnings.filterwarnings("ignore")

# In[1]:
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
    train_end = int(n_samples * 0.6)       # 70% 训练
    val_end = train_end + int(n_samples * 0.2)  # 20% 验证
    # 剩余部分为测试集（约10%）
    # 划分数据集
    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]
    return X_train, X_val, X_test, y_train, y_val, y_test


##Proposed Method Hybrid CEEMDAN-EWT(非重构)-LSTM
def ceemdan_ewt_lstm(datass,look_back):

    # 1. 数据提取
    series = datass.iloc[:, 1].values
    
    # 2. CEEMDAN 分解
    emd = CEEMDAN(epsilon=0.05)
    emd.noise_seed(12345)
    imfs = emd(series)
    imfs_df = pd.DataFrame(imfs.T)  # 分量存储为 (n_samples, n_imfs)
    
    # 3. EWT 去噪 
    imf1 = imfs_df.iloc[:, 0].values   #imf1是一维数组
    ewt_result1,  mfb1 ,boundaries1 = ewtpy.EWT1D(imf1, N =3)  #imf1 自适应地分解为 3 个分量
    ewt_df1 = pd.DataFrame(ewt_result1)
    
    imf2 = imfs_df.iloc[:, 1].values   #imf2是一维数组
    ewt_result2,  mfb2 ,boundaries2 = ewtpy.EWT1D(imf2, N =3)  #imf1 自适应地分解为 3 个分量
    ewt_df2 = pd.DataFrame(ewt_result2)    
    # EWTs + 其他IMFs
    reconstructed_imfs = pd.concat([ewt_df1,ewt_df2,imfs_df.iloc[:, 2:]], axis=1)  
    
    # 4. 对各分量进行LSTM预测
    pred_test=[]
    # 对 new_ceemdan 中的每一列数据进行训练集和测试集的划分
    for idx in range(reconstructed_imfs.shape[1]):
        component = reconstructed_imfs.iloc[:, idx].values
        
        # 划分数据集（保持时间顺序）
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
        
        # 调整输入形状为 LSTM 格式 (samples, time_steps, features)
        X_train_reshaped = X_train_scaled.reshape(X_train_scaled.shape[0], look_back, 1)
        X_val_reshaped = X_val_scaled.reshape(X_val_scaled.shape[0], look_back, 1)
        X_test_reshaped = X_test_scaled.reshape(X_test_scaled.shape[0], look_back, 1)

        np.random.seed(1234)
        tf.random.set_seed(1234)      
    
        # 构建LSTM模型
        model = Sequential()
        model.add(LSTM(128,activation='relu',input_shape=(look_back, 1)))
        model.add(Dense(64,activation='relu')) # 添加全连接层提升非线性能力
        model.add(Dense(1)) 
        optimizer = Adam(learning_rate=0.001)
        model.compile(loss='mse',optimizer=optimizer)

        # 训练模型（添加早停）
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
        y_pred = model.predict(X_test_scaled, verbose=0)
        y_pred =y_pred.reshape(-1,1)  #.reshape将一维数组转为二维
        y_pred = sc_y.inverse_transform(y_pred)
        pred_test.append(y_pred) 
        
    # 5. 合并各分量预测结果
    pred_test=np.array(pred_test)   #(9, 196, 1) 可以将其看作是包含9 个形状为 (196, 1) 的二维数组。
    y_pred_test = np.sum(np.hstack(pred_test), axis=1) #hstack后(196, 9)
    y_pred_test=y_pred_test.reshape(-1,1)
    #6. 评估
    X, y = createXy(series, look_back)
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
#     sc_y = StandardScaler()
#     y_train_scaled = sc_y.fit_transform(y_train)
#     y_test_scaled = sc_y.transform(y_test)
#     y_test_true = sc_y.inverse_transform(y_test_scaled)
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca




##Proposed Method Hybrid CEEMDAN-EWT(非重构)-GRU
def ceemdan_ewt_gru(datass,look_back):

    # 1. 数据提取
    series = datass.iloc[:, 1].values
    
    # 2. CEEMDAN 分解
    emd = CEEMDAN(epsilon=0.05)
    emd.noise_seed(12345)
    imfs = emd(series)
    imfs_df = pd.DataFrame(imfs.T)  # 分量存储为 (n_samples, n_imfs)
    
    # 3. EWT 去噪 
    imf1 = imfs_df.iloc[:, 0].values   #imf1是一维数组
    ewt_result1,  mfb1 ,boundaries1 = ewtpy.EWT1D(imf1, N =3)  #imf1 自适应地分解为 3 个分量
    ewt_df1 = pd.DataFrame(ewt_result1)
    
    imf2 = imfs_df.iloc[:, 1].values   #imf2是一维数组
    ewt_result2,  mfb2 ,boundaries2 = ewtpy.EWT1D(imf2, N =3)  #imf1 自适应地分解为 3 个分量
    ewt_df2 = pd.DataFrame(ewt_result2)    
    # EWTs + 其他IMFs
    reconstructed_imfs = pd.concat([ewt_df1,ewt_df2,imfs_df.iloc[:, 2:]], axis=1) 
    
    # 4. 对各分量进行LSTM预测
    pred_test=[]
    # 对 new_ceemdan 中的每一列数据进行训练集和测试集的划分
    for idx in range(reconstructed_imfs.shape[1]):
        component = reconstructed_imfs.iloc[:, idx].values
        
        # 划分数据集（保持时间顺序）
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
        
        # 调整输入形状为 LSTM 格式 (samples, time_steps, features)
        X_train_reshaped = X_train_scaled.reshape(X_train_scaled.shape[0], look_back, 1)
        X_val_reshaped = X_val_scaled.reshape(X_val_scaled.shape[0], look_back, 1)
        X_test_reshaped = X_test_scaled.reshape(X_test_scaled.shape[0], look_back, 1)

        np.random.seed(1234)
        tf.random.set_seed(1234)      
    
        # 构建GRU模型
        model = Sequential()
        model.add(GRU(79,activation='relu',input_shape=(look_back, 1)))
        model.add(Dense(125,activation='relu')) 
        model.add(Dropout(0.316))  
        model.add(Dense(1)) 
        optimizer = Adam(learning_rate=0.0019)
        model.compile(loss='mse',optimizer=optimizer)

        # 训练模型（添加早停）
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        history = model.fit(
            X_train_reshaped, y_train_scaled.flatten(),
            epochs=100,
            batch_size=36,
            validation_data=(X_val_reshaped, y_val_scaled.flatten()),
            callbacks=[early_stop],
            verbose=0
        )

        # 预测并逆标准化
        y_pred = model.predict(X_test_scaled, verbose=0)
        y_pred =y_pred.reshape(-1,1)  #.reshape将一维数组转为二维
        y_pred = sc_y.inverse_transform(y_pred)
        pred_test.append(y_pred) 
        
    # 5. 合并各分量预测结果
    pred_test=np.array(pred_test)   #(9, 196, 1) 可以将其看作是包含9 个形状为 (196, 1) 的二维数组。
    y_pred_test = np.sum(np.hstack(pred_test), axis=1) #hstack后(196, 9)
    y_pred_test=y_pred_test.reshape(-1,1)
    #6. 评估
    X, y = createXy(series, look_back)
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
#     sc_y = StandardScaler()
#     y_train_scaled = sc_y.fit_transform(y_train)
#     y_test_scaled = sc_y.transform(y_test)
#     y_test_true = sc_y.inverse_transform(y_test_scaled)
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca













