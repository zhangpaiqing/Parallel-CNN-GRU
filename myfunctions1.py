#!/usr/bin/env python
# coding: utf-8

import os 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from math import sqrt

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, GRU, Dense, Input, Conv1D, BatchNormalization, Activation, Add, GlobalAveragePooling1D, Embedding, MultiHeadAttention, LayerNormalization, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA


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


# 按照6:2:2划分训练验证测试集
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
    train_end = int(n_samples * 0.6)       # 60% 训练
    val_end = train_end + int(n_samples * 0.2)  # 20% 验证
    # 剩余部分为测试集（约20%）
    # 划分数据集
    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]
    return X_train, X_val, X_test, y_train, y_val, y_test


# 模型
def gru_model(datass,look_back):  
    """
    datass：输入的数据集，通常是一个 pandas.DataFrame 对象。
    look_back：时间步长，即用于预测下一个时间步的历史数据的长度。
    """
    # 1. 数据提取
    series = datass.iloc[:, 1].values
    
    # 2. 生成滑动窗口数据
    X, y = createXy(series, look_back)
    
    # 3. 划分数据集（训练+验证+测试）
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    
    # 4. 数据标准化（特征和标签分开处理）
    sc_X = StandardScaler()
    sc_y = StandardScaler()
    # 训练集拟合标准化器
    X_train_scaled = sc_X.fit_transform(X_train)
    y_train_scaled = sc_y.fit_transform(y_train)
    # 验证集和测试集转换
    X_val_scaled = sc_X.transform(X_val)
    y_val_scaled = sc_y.transform(y_val)
    X_test_scaled = sc_X.transform(X_test)
    y_test_scaled = sc_y.transform(y_test)
    
    # 5. 调整数据形状为GRU输入格式 (samples, time_steps, features)
    X_train_reshaped = X_train_scaled.reshape((X_train_scaled.shape[0], look_back, 1))
    X_val_reshaped = X_val_scaled.reshape((X_val_scaled.shape[0], look_back, 1))
    X_test_reshaped = X_test_scaled.reshape((X_test_scaled.shape[0], look_back, 1))
      
    np.random.seed(1234)
    tf.random.set_seed(1234)
    
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    # 6. 构建GRU模型
    model = Sequential()
    model.add(GRU(79, activation='relu', input_shape=(look_back, 1)))  
    '''
     input_shape=(look_back,1)这个1必须有。
     GRU 层，input_shape的格式通常是(时间步长, 特征维度)。这里的look_back代表时间步长，意味着 GRU 层在处理输入数据时，
     会按look_back个时间步长为一组来处理。而1代表特征维度，说明每个时间步上只有一个特征。
     例如，如果我们在做时间序列预测，预测每天的温度，这里look_back可能是过去 10 天，
     即我们以过去 10 天的温度数据作为一个输入序列，而每天的温度就是一个特征，所以特征维度为 1。
     而全连接层（Dense层）的input_shape只需要考虑输入特征数量。
    '''
    model.add(Dense(125, activation='relu')) # 添加全连接层提升非线性能力根据最优参数125个单元）
    model.add(Dropout(0.316))  ## 添加Dropout层（最优dropout率0.316）
    model.add(Dense(1)) 
    optimizer = Adam(learning_rate=0.0019)  ## 使用最优学习率0.0019
    model.compile(loss='mse', optimizer=optimizer)
#    model.summary()
    

   # 7. 训练模型（添加早停）
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    '''
    model.fit(X,y)用法：X其形状应该与GRU层定义的input_shape相匹配，即X应该是一个三维数组，形状为(样本数量, look_back, 1)
    y对于单值预测任务，y应该是一个一维数组
    '''
    model.fit(
        X_train_reshaped, y_train_scaled.flatten(),
        epochs=100,
        batch_size=36,  #使用最优批次大小36）
        validation_data=(X_val_reshaped, y_val_scaled.flatten()),
        callbacks=[early_stop],
        verbose=0
    )
    
   # 8. 预测测试集
    y_pred_test_gru = model.predict(X_test_scaled, verbose=0)  # 修改：变量名改为y_pred_test_gru
    y_pred_test_gru = y_pred_test_gru.reshape(-1, 1)  # .reshape将一维数组转为二维
    y_pred_test = sc_y.inverse_transform(y_pred_test_gru)
    
    
    # 9. 计算评估指标
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca

def lstm_model(datass,look_back):
    """
    datass：输入的数据集，通常是一个 pandas.DataFrame 对象。
    look_back：时间步长，即用于预测下一个时间步的历史数据的长度。
    """
    # 1. 数据提取
    series = datass.iloc[:, 1].values
    
    # 2. 生成滑动窗口数据
    X, y = createXy(series, look_back)
    
    # 3. 划分数据集（训练+验证+测试）
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    
    # 4. 数据标准化（特征和标签分开处理）
    sc_X = StandardScaler()
    sc_y = StandardScaler()
    # 训练集拟合标准化器
    X_train_scaled = sc_X.fit_transform(X_train)
    y_train_scaled = sc_y.fit_transform(y_train)
    # 验证集和测试集转换
    X_val_scaled = sc_X.transform(X_val)
    y_val_scaled = sc_y.transform(y_val)
    X_test_scaled = sc_X.transform(X_test)
    y_test_scaled = sc_y.transform(y_test)
    
    # 5. 调整数据形状为LSTM输入格式 (samples, time_steps, features)
    X_train_reshaped = X_train_scaled.reshape((X_train_scaled.shape[0], look_back, 1))
    X_val_reshaped = X_val_scaled.reshape((X_val_scaled.shape[0], look_back, 1))
    X_test_reshaped = X_test_scaled.reshape((X_test_scaled.shape[0], look_back, 1))
      
    np.random.seed(1234)
    tf.random.set_seed(1234)
    
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    # 6. 构建LSTM模型
    model = Sequential()
    model.add(LSTM(79,activation='relu',input_shape=(look_back,1))) #
    '''
     input_shape=(look_back,1)这个1必须有。
     LSTM 层，input_shape的格式通常是(时间步长, 特征维度)。这里的look_back代表时间步长，意味着 LSTM 层在处理输入数据时，
     会按look_back个时间步长为一组来处理。而1代表特征维度，说明每个时间步上只有一个特征。
     例如，如果我们在做时间序列预测，预测每天的温度，这里look_back可能是过去 10 天，
     即我们以过去 10 天的温度数据作为一个输入序列，而每天的温度就是一个特征，所以特征维度为 1。
     而全连接层（Dense层）的input_shape只需要考虑输入特征数量。
    '''
    model.add(Dense(125,activation='relu')) # 添加全连接层提升非线性能力
    model.add(Dropout(0.316))
    model.add(Dense(1)) 
    optimizer = Adam(learning_rate=0.0019)
    model.compile(loss='mse',optimizer=optimizer)
#    model.summary()
    

   # 7. 训练模型（添加早停）
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    '''
    model.fit(X,y)用法：X其形状应该与LSTM层定义的input_shape相匹配，即X应该是一个三维数组，形状为(样本数量, look_back, 1)
    y对于单值预测任务，y应该是一个一维数组
    '''
    model.fit(
        X_train_reshaped, y_train_scaled.flatten(),
        epochs=100,
        batch_size=36,
        validation_data=(X_val_reshaped, y_val_scaled.flatten()),
        callbacks=[early_stop],
        verbose=0
    )
    
   # 8. 预测测试集
    y_pred_test_lstm = model.predict(X_test_scaled, verbose=0)
    y_pred_test_lstm =y_pred_test_lstm.reshape(-1,1)  #.reshape将一维数组转为二维
    y_pred_test = sc_y.inverse_transform(y_pred_test_lstm)
    
    
    # 9. 计算评估指标
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca

def xgboost_model(datass, look_back):  
    """
    datass：输入的数据集，通常是一个 pandas.DataFrame 对象。
    look_back：时间步长，即用于预测下一个时间步的历史数据的长度。
    """
    # 1. 数据提取
    series = datass.iloc[:, 1].values
    
    # 2. 生成滑动窗口数据
    X, y = createXy(series, look_back)
    
    # 3. 划分数据集（训练+验证+测试）
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    
    # 4. 数据标准化（特征和标签分开处理）
    sc_X = StandardScaler()
    sc_y = StandardScaler()
    # 训练集拟合标准化器
    X_train_scaled = sc_X.fit_transform(X_train)
    y_train_scaled = sc_y.fit_transform(y_train)
    # 验证集和测试集转换
    X_val_scaled = sc_X.transform(X_val)
    y_val_scaled = sc_y.transform(y_val)
    X_test_scaled = sc_X.transform(X_test)
    y_test_scaled = sc_y.transform(y_test)
    
    # 5. 对于XGBoost，不需要调整数据形状，保持二维数组即可
    # XGBoost输入格式：(samples, features)
    
    np.random.seed(1234)
    tf.random.set_seed(1234)
    
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    # 6. 构建XGBoost模型（修改：将LSTM替换为XGBoost）
    model = XGBRegressor(
        n_estimators=100,      # 树的数量
        max_depth=6,           # 树的最大深度
        learning_rate=0.1,     # 学习率
        random_state=1234,     # 随机种子
        subsample=0.8,         # 每棵树使用的样本比例
        colsample_bytree=0.8   # 每棵树使用的特征比例
    )
    
    # 7. 训练模型（XGBoost使用验证集进行早停）
    model.fit(
        X_train_scaled, y_train_scaled.flatten(),
        eval_set=[(X_val_scaled, y_val_scaled.flatten())],
        early_stopping_rounds=10,  # 早停轮数
        verbose=0
    )
    
    # 8. 预测测试集
    y_pred_test_xgb = model.predict(X_test_scaled)  # 修改：变量名改为y_pred_test_xgb
    y_pred_test_xgb = y_pred_test_xgb.reshape(-1, 1)  # .reshape将一维数组转为二维
    y_pred_test = sc_y.inverse_transform(y_pred_test_xgb)
    
    
    # 9. 计算评估指标
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca

def gbdt_model(datass, look_back):  
    """
    datass：输入的数据集，通常是一个 pandas.DataFrame 对象。
    look_back：时间步长，即用于预测下一个时间步的历史数据的长度。
    """
    # 1. 数据提取
    series = datass.iloc[:, 1].values
    
    # 2. 生成滑动窗口数据
    X, y = createXy(series, look_back)
    
    # 3. 划分数据集（训练+验证+测试）
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    
    # 4. 数据标准化（特征和标签分开处理）
    sc_X = StandardScaler()
    sc_y = StandardScaler()
    # 训练集拟合标准化器
    X_train_scaled = sc_X.fit_transform(X_train)
    y_train_scaled = sc_y.fit_transform(y_train)
    # 验证集和测试集转换
    X_val_scaled = sc_X.transform(X_val)
    y_val_scaled = sc_y.transform(y_val)
    X_test_scaled = sc_X.transform(X_test)
    y_test_scaled = sc_y.transform(y_test)
    
    # 5. 对于GBDT，不需要调整数据形状，保持二维数组即可
    # GBDT输入格式：(samples, features)
    
    np.random.seed(1234)
    tf.random.set_seed(1234)
    
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    # 6. 构建GBDT模型（修改：将LSTM替换为GBDT）
    model = GradientBoostingRegressor(
        n_estimators=100,      # 弱学习器的最大迭代次数
        learning_rate=0.1,     # 学习率
        max_depth=3,           # 单个回归估计器的最大深度
        min_samples_split=2,   # 分裂内部节点所需的最小样本数
        min_samples_leaf=1,    # 叶节点所需的最小样本数
        subsample=1.0,         # 用于拟合个体基础学习器的样本比例
        random_state=1234,     # 随机种子
        validation_fraction=0.1,  # 用于早期停止的验证集比例
        n_iter_no_change=10,   # 早停的迭代次数
        tol=1e-4               # 早停的容忍度
    )
    
    # 7. 训练模型（GBDT使用内置早停）
    model.fit(
        X_train_scaled, y_train_scaled.flatten()
    )
    
    # 8. 预测测试集
    y_pred_test_gbdt = model.predict(X_test_scaled)  # 修改：变量名改为y_pred_test_gbdt
    y_pred_test_gbdt = y_pred_test_gbdt.reshape(-1, 1)  # .reshape将一维数组转为二维
    y_pred_test = sc_y.inverse_transform(y_pred_test_gbdt)
    
    
    # 9. 计算评估指标
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca

def tcn_model(datass, look_back):
    """
    datass：输入的数据集，通常是一个 pandas.DataFrame 对象。
    look_back：时间步长，即用于预测下一个时间步的历史数据的长度。
    """
    # 1. 数据提取
    series = datass.iloc[:, 1].values
    
    # 2. 生成滑动窗口数据
    X, y = createXy(series, look_back)
    
    # 3. 划分数据集（训练+验证+测试）
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    
    # 4. 数据标准化（特征和标签分开处理）
    sc_X = StandardScaler()
    sc_y = StandardScaler()
    # 训练集拟合标准化器
    X_train_scaled = sc_X.fit_transform(X_train)
    y_train_scaled = sc_y.fit_transform(y_train)
    # 验证集和测试集转换
    X_val_scaled = sc_X.transform(X_val)
    y_val_scaled = sc_y.transform(y_val)
    X_test_scaled = sc_X.transform(X_test)
    y_test_scaled = sc_y.transform(y_test)
    
    # 5. 调整数据形状为TCN输入格式 (samples, time_steps, features)
    X_train_reshaped = X_train_scaled.reshape((X_train_scaled.shape[0], look_back, 1))
    X_val_reshaped = X_val_scaled.reshape((X_val_scaled.shape[0], look_back, 1))
    X_test_reshaped = X_test_scaled.reshape((X_test_scaled.shape[0], look_back, 1))
      
    np.random.seed(1234)
    tf.random.set_seed(1234)
    
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    # 6. 构建简化版TCN模型（使用TensorFlow内置组件）
    model = Sequential()
    
    # 第一层因果卷积
    model.add(Conv1D(filters=64, kernel_size=3, padding='causal', 
                     activation='relu', input_shape=(look_back, 1)))
    model.add(BatchNormalization())
    
    # 第二层因果卷积（膨胀率=2）
    model.add(Conv1D(filters=64, kernel_size=3, padding='causal', 
                     dilation_rate=2, activation='relu'))
    model.add(BatchNormalization())
    
    # 第三层因果卷积（膨胀率=4）
    model.add(Conv1D(filters=64, kernel_size=3, padding='causal', 
                     dilation_rate=4, activation='relu'))
    model.add(BatchNormalization())
    
    # 第四层因果卷积（膨胀率=8）
    model.add(Conv1D(filters=64, kernel_size=3, padding='causal', 
                     dilation_rate=8, activation='relu'))
    model.add(BatchNormalization())
    
    # 全局平均池化
    model.add(GlobalAveragePooling1D())
    
    # 全连接层
    model.add(Dense(64, activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1))
    
    optimizer = Adam(learning_rate=0.001)
    model.compile(loss='mse', optimizer=optimizer)
    #model.summary()
    
    # 7. 训练模型（添加早停）
    early_stop = EarlyStopping(
        monitor='val_loss', 
        patience=15, 
        restore_best_weights=True,
        min_delta=0.0001
    )
    
    history = model.fit(
        X_train_reshaped, y_train_scaled.flatten(),
        epochs=200,
        batch_size=32,
        validation_data=(X_val_reshaped, y_val_scaled.flatten()),
        callbacks=[early_stop],
        verbose=0
    )
    
    # 8. 预测测试集
    y_pred_test_tcn = model.predict(X_test_reshaped, verbose=0)
    y_pred_test_tcn = y_pred_test_tcn.reshape(-1, 1)
    y_pred_test = sc_y.inverse_transform(y_pred_test_tcn)
    
    # 9. 计算评估指标
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca

def transformer_model(datass, look_back):
    """
    datass：输入的数据集，通常是一个 pandas.DataFrame 对象。
    look_back：时间步长，即用于预测下一个时间步的历史数据的长度。
    """
    # 1. 数据提取
    series = datass.iloc[:, 1].values
    
    # 2. 生成滑动窗口数据
    X, y = createXy(series, look_back)
    
    # 3. 划分数据集（训练+验证+测试）
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    
    # 4. 数据标准化（特征和标签分开处理）
    sc_X = StandardScaler()
    sc_y = StandardScaler()
    # 训练集拟合标准化器
    X_train_scaled = sc_X.fit_transform(X_train)
    y_train_scaled = sc_y.fit_transform(y_train)
    # 验证集和测试集转换
    X_val_scaled = sc_X.transform(X_val)
    y_val_scaled = sc_y.transform(y_val)
    X_test_scaled = sc_X.transform(X_test)
    y_test_scaled = sc_y.transform(y_test)
    
    # 5. 调整数据形状为Transformer输入格式 (samples, time_steps, features)
    X_train_reshaped = X_train_scaled.reshape((X_train_scaled.shape[0], look_back, 1))
    X_val_reshaped = X_val_scaled.reshape((X_val_scaled.shape[0], look_back, 1))
    X_test_reshaped = X_test_scaled.reshape((X_test_scaled.shape[0], look_back, 1))
      
    np.random.seed(1234)
    tf.random.set_seed(1234)
    
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    # 6. 构建Transformer模型
    inputs = Input(shape=(look_back, 1))
    
    # 首先通过一个全连接层提升维度
    x = Dense(64, activation='relu')(inputs)
    
    # 多头注意力层
    attention_output = MultiHeadAttention(
        num_heads=8, 
        key_dim=64,
        dropout=0.1
    )(x, x)  # 自注意力：query, value, key都是同一个输入
    
    # 残差连接和层归一化
    x = LayerNormalization()(x + attention_output)
    
    # 前馈网络
    ffn_output = Dense(128, activation='relu')(x)
    ffn_output = Dense(64, activation='relu')(ffn_output)
    ffn_output = Dropout(0.1)(ffn_output)
    
    # 第二个残差连接和层归一化
    x = LayerNormalization()(x + ffn_output)
    
    # 全局平均池化
    x = GlobalAveragePooling1D()(x)
    
    # 输出层
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    outputs = Dense(1)(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    optimizer = Adam(learning_rate=0.001)
    model.compile(loss='mse', optimizer=optimizer)
    #model.summary()
    
    # 7. 训练模型（添加早停）
    early_stop = EarlyStopping(
        monitor='val_loss', 
        patience=20, 
        restore_best_weights=True,
        min_delta=0.0001
    )
    
    history = model.fit(
        X_train_reshaped, y_train_scaled.flatten(),
        epochs=200,
        batch_size=32,
        validation_data=(X_val_reshaped, y_val_scaled.flatten()),
        callbacks=[early_stop],
        verbose=0
    )
    
    # 8. 预测测试集
    y_pred_test_transformer = model.predict(X_test_reshaped, verbose=0)
    y_pred_test_transformer = y_pred_test_transformer.reshape(-1, 1)
    y_pred_test = sc_y.inverse_transform(y_pred_test_transformer)
    
    # 9. 计算评估指标
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca

def svr_model(datass,look_back):
    """
    datass：pandas.DataFrame 对象。
    look_back：时间步长，即用于预测下一个时间步的历史数据的长度。
    """
    # 1. 数据提取
    series = datass.iloc[:, 1].values
    
    # 2. 生成滑动窗口数据
    X, y = createXy(series, look_back)
    
    # 3. 划分数据集（训练+验证+测试）
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    
    # 4. 数据标准化
    sc_X = StandardScaler()
    sc_y = StandardScaler()
    # 训练集拟合标准化
    X_train_scaled = sc_X.fit_transform(X_train)
    y_train_scaled = sc_y.fit_transform(y_train)
    # 验证集和测试集转换
    X_val_scaled = sc_X.transform(X_val)
    y_val_scaled = sc_y.transform(y_val)
    X_test_scaled = sc_X.transform(X_test)
    y_test_scaled = sc_y.transform(y_test)
         
    np.random.seed(1234)
    tf.random.set_seed(1234)
    
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    # 5. 构建SVR模型
    grid = SVR(kernel='rbf')
    # 6. 训练模型：
    '''
        SVR中fit(X,y) 用法：X通常为 numpy.ndarray 且必须是二维，也可以是df，scikit-learn 会自动将其转换为 NumPy 数组进行处理。
        # y对于单变量回归，通常是一维array或 Series 类型；对于多变量回归，是二维的array 或 DataFrame 类型。
        # 在这里我统一X，y都是array。
     '''
    grid.fit(X_train_scaled,y_train_scaled.flatten())
    # 7. 预测测试集
    y_pred_test_svr= grid.predict(X_test_scaled)
    y_pred_test_svr=y_pred_test_svr.reshape(-1,1)  #.reshape将一维数组转为二维
    y_pred_test= sc_y.inverse_transform (y_pred_test_svr)
    
    # 8. 计算评估指标
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca

def ann_model(datass,look_back):
    """
    datass：输入的数据集，通常是一个 pandas.DataFrame 对象。
    look_back：时间步长，即用于预测下一个时间步的历史数据的长度。
    """
    # 1. 提取数值列
    series = datass.iloc[:, 1].values
    
    # 2. 生成滑动窗口数据
    X, y = createXy(series, look_back)
    
    # 3. 划分数据集（训练+验证+测试）
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    
    # 4. 数据标准化（特征和标签分开处理）
    sc_X = StandardScaler()
    sc_y = StandardScaler()
    # 训练集拟合标准化器
    X_train_scaled = sc_X.fit_transform(X_train)
    y_train_scaled = sc_y.fit_transform(y_train)
    # 验证集和测试集转换
    X_val_scaled = sc_X.transform(X_val)
    y_val_scaled = sc_y.transform(y_val)
    X_test_scaled = sc_X.transform(X_test)
    y_test_scaled = sc_y.transform(y_test)
         
    np.random.seed(1234)
    tf.random.set_seed(1234)
    
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    # 5. 构建ANN模型
    model = Sequential()
    model.add(Dense(128,activation='relu',input_shape=(look_back, )))  #全连接层（Dense层）的input_shape只需要考虑输入特征数量
    model.add(Dense(64, activation='relu'))
    model.add(Dense(1)) # 输出层
    optimizer = Adam(learning_rate=0.001)
    model.compile(loss='mse',optimizer=optimizer)   

    # 6. 训练模型（添加早停机制）
    ''' 在深度学习模型训练过程中，随着训练轮数（epoch）的增加，模型在训练集上的表现通常会越来越好，但在验证集上可能会先提升后下降，
       出现过拟合现象。EarlyStopping 回调函数的作用就是在监测到模型在验证集上的性能不再提升时，提前停止训练，从而避免过拟合，
       同时还可以选择恢复到性能最好时的模型权重。
       monitor含义：指定要监测的指标,'val_loss'（验证集损失）
       patience=10含义：如果在连续 10 个 epoch 中，验证集损失都没有下降（对于 monitor='val_loss' 的情况），则停止训练
       restore_best_weights含义：设置为 True 表示在停止训练时，将模型的权重恢复到监测指标表现最好时的权重
       
    '''
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    '''
    ANN中fit(X,y) 用法：X通常为array 类型，形状需要与模型输入层的 input_shape 参数相匹配，model.add(Dense(128, activation='relu', input_shape=(look_back, ))) 表明输入层期望的输入形状为 (look_back,)，所以X形状为 (n_samples, look_back)
    y通常为array 类型，model.add(Dense(1)) 表明输出层只有一个神经元，所以y应该是一个一维数组，形状为 (n_samples,)
    
    '''
    model.fit(
        X_train_scaled, y_train_scaled.flatten(),
        epochs=100,
        batch_size=64,
        validation_data=(X_val_scaled, y_val_scaled.flatten()),
        callbacks=[early_stop],
        verbose=0
    )    
    # 7. 预测测试集
    y_pred_test_ann = model.predict(X_test_scaled, verbose=0)
    y_pred_test_ann =y_pred_test_ann.reshape(-1,1)  #.reshape将一维数组转为二维
    y_pred_test = sc_y.inverse_transform(y_pred_test_ann)
    
    
    # 8. 计算评估指标
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca

def rf_model(datass,look_back):
    """
    datass：输入的数据集，通常是一个 pandas.DataFrame 对象。
    look_back：时间步长，即用于预测下一个时间步的历史数据的长度。
    """
    # 1. 提取数值列
    series = datass.iloc[:, 1].values
    
    # 2. 生成滑动窗口数据
    X, y = createXy(series, look_back)
    
    # 3. 划分数据集（训练+验证+测试）
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    
    # 4. 数据标准化（特征和标签分开处理）
    sc_X = StandardScaler()
    sc_y = StandardScaler()
    # 训练集拟合标准化器
    X_train_scaled = sc_X.fit_transform(X_train)
    y_train_scaled = sc_y.fit_transform(y_train)
    # 验证集和测试集转换
    X_val_scaled = sc_X.transform(X_val)
    y_val_scaled = sc_y.transform(y_val)
    X_test_scaled = sc_X.transform(X_test)
    y_test_scaled = sc_y.transform(y_test)
         
    np.random.seed(1234)
    tf.random.set_seed(1234)
    
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    # 5. 构建RF模型
    grid = RandomForestRegressor()
    
    # 6. 训练模型
    grid.fit(X_train_scaled,y_train_scaled.ravel())
  
    # 7. 预测测试集
    y_pred_test_rf = grid.predict(X_test_scaled)
    y_pred_test_rf =y_pred_test_rf.reshape(-1,1)  #.reshape将一维数组转为二维
    y_pred_test = sc_y.inverse_transform(y_pred_test_rf)
    
    
    # 8. 计算评估指标
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca

def lr_model(datass,look_back):
    
    series = datass.iloc[:, 1].values
    
    X, y = createXy(series, look_back)
    
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    
    sc_X = StandardScaler()
    sc_y = StandardScaler()
    X_train_scaled = sc_X.fit_transform(X_train)
    y_train_scaled = sc_y.fit_transform(y_train)
    X_val_scaled = sc_X.transform(X_val)
    y_val_scaled = sc_y.transform(y_val)
    X_test_scaled = sc_X.transform(X_test)
    y_test_scaled = sc_y.transform(y_test)    
 
    grid = LinearRegression()
    
    grid.fit(X_train_scaled,y_train_scaled.flatten())
    y_pred_test_lr= grid.predict(X_test_scaled)
    y_pred_test_lr=y_pred_test_lr.reshape(-1,1)  
    y_pred_test= sc_y.inverse_transform (y_pred_test_lr)
    
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca


def arima_model(datass, look_back):
    """
    ARIMA模型
    datass：输入的数据集，通常是一个 pandas.DataFrame 对象。
    look_back：时间步长，即用于预测下一个时间步的历史数据的长度。
    """
  
    # 1. 数据提取
    series = datass.iloc[:, 1].values
    
    # 2. 生成滑动窗口数据
    X, y = createXy(series, look_back)
    
    # 3. 划分数据集（训练+验证+测试）
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test(X, y)
    
    # 4. ARIMA不需要标准化，直接使用原始数据
    # 但需要将训练数据重新组合成完整的时间序列
    train_series = series[:int(len(series) * 0.7) + look_back]
    
    np.random.seed(1234)
    
    # 5. 自动确定ARIMA参数 (p,d,q)
    def find_best_arima(data, max_p=5, max_d=2, max_q=5):
        """
        通过网格搜索找到最佳ARIMA参数
        """
        best_aic = np.inf
        best_order = None
        best_model = None
        
        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    try:
                        model = ARIMA(data, order=(p, d, q))
                        fitted_model = model.fit()
                        if fitted_model.aic < best_aic:
                            best_aic = fitted_model.aic
                            best_order = (p, d, q)
                            best_model = fitted_model
                    except:
                        continue
        
        return best_order, best_model
    
    # 6. 寻找最佳ARIMA参数
    best_order, best_model = find_best_arima(train_series)
    
    if best_model is None:
        # 如果自动选择失败，使用默认参数 (1,1,1)
        best_model = ARIMA(train_series, order=(1, 1, 1)).fit()
        best_order = (1, 1, 1)
    
    print(f"Best ARIMA order: {best_order}")
    
    # 7. 预测测试集
    # 计算需要预测的步数
    forecast_steps = len(y_test)
    
    # 进行预测
    forecast_result = best_model.get_forecast(steps=forecast_steps)
    y_pred_test = forecast_result.predicted_mean
    
    # 确保预测结果形状正确
    y_pred_test = np.array(y_pred_test).reshape(-1, 1)
    
    # 8. 计算评估指标
    y_test_true = y_test
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_test_true - y_pred_test) / (y_test_true + 1e-8))) * 100
    rmse = sqrt(mean_squared_error(y_test_true, y_pred_test))
    mae = mean_absolute_error(y_test_true, y_pred_test)
    r2 = r2_score(y_test_true, y_pred_test)
    ca = 0.33 * (rmse + mae + (1 - r2))

    return y_test_true,y_pred_test,mape,rmse,mae,r2,ca













