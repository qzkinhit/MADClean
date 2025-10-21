from sklearn.ensemble import IsolationForest
import numpy as np


def if_det(data):
    # 示例数据 (包含多个特征)
    data = data.reshape(-1, 1)

    # 初始化 Isolation Forest 模型
    iso_forest = IsolationForest(contamination=0.1, random_state=0)  # contamination 表示异常值的预期比例
    return iso_forest.fit_predict(data)


def sd(data, k=1.5):
    # 计算均值和标准差
    mean = np.mean(data)
    std_dev = np.std(data)

    # 定义异常值范围 (这里使用 3 个标准差)
    lower_bound = mean - k * std_dev
    upper_bound = mean + k * std_dev

    res = []
    for i in range(len(data)):
        x = data[i]
        if x < lower_bound or x > upper_bound:
            res.append(-1)
        else:
            res.append(1)
    return np.array(res)



def iqr(data, k=1.5):
    Q1 = np.percentile(data, 25)
    Q3 = np.percentile(data, 75)
    IQR = Q3 - Q1

    # 定义异常值范围
    lower_bound = Q1 - k * IQR
    upper_bound = Q3 + k * IQR

    res = []
    for i in range(len(data)):
        x = data[i]
        if x < lower_bound or x > upper_bound:
            res.append(-1)
        else:
            res.append(1)
    return np.array(res)


def detect_score(data):
    detect = [0 for _ in range(3)]

    detect[0] = if_det(data)
    detect[1] = sd(data)
    detect[2] = iqr(data)
    for i in range(1, len(detect)):
        detect[0] += detect[i]
    return [1 if x > 0 else -1 for x in detect[0]]


data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 100])
