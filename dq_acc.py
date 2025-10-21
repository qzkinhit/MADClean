from sklearn.ensemble import IsolationForest
import numpy as np


def if_det(clean_candidates, data):
    # 示例数据 (包含多个特征)
    data = data.reshape(-1, 1)

    # 初始化 Isolation Forest 模型
    iso_forest = IsolationForest(contamination=0.1, random_state=0)  # contamination 表示异常值的预期比例
    iso_forest.fit(data)
    result = []
    for i in range(len(clean_candidates)):
        outliers = iso_forest.predict(np.array(clean_candidates[i]).reshape(-1, 1))
        result.append([1 if x == -1 else 0 for x in outliers])
    # 标记结果
    # -1 表示异常值，1 表示正常值
    return np.array(result)


def sd(clean_candidates, data, k=0.8):
    # 计算均值和标准差
    mean = np.mean(data)
    std_dev = np.std(data)

    # 定义异常值范围 (这里使用 3 个标准差)
    lower_bound = mean - k * std_dev
    upper_bound = mean + k * std_dev
    result = []
    for i in range(len(clean_candidates)):
        dp_temp = []
        for j in range(len(clean_candidates[i])):
            x = clean_candidates[i][j]
            if x < lower_bound or x > upper_bound:
                dp_temp.append(1)
            else:
                dp_temp.append(0)
        result.append(np.array(dp_temp))
    return np.array(result)



def iqr(clean_candidates, data, k=1):
    Q1 = np.percentile(data, 25)
    Q3 = np.percentile(data, 75)
    IQR = Q3 - Q1

    # 定义异常值范围
    lower_bound = Q1 - k * IQR
    upper_bound = Q3 + k * IQR
    result = []
    for i in range(len(clean_candidates)):
        dp_temp = []
        for j in range(len(clean_candidates[i])):
            x = clean_candidates[i][j]
            if x < lower_bound or x > upper_bound:
                dp_temp.append(1)
            else:
                dp_temp.append(0)
        result.append(np.array(dp_temp))
    return np.array(result)


def special(clean_candidates, data, k=1):
    Q1 = np.percentile(data, 25)
    Q3 = np.percentile(data, 75)
    IQR = Q3 - Q1

    # 定义异常值范围
    lower_bound = Q1 - k * IQR
    upper_bound = Q3 + k * IQR
    result = []
    for i in range(len(clean_candidates)):
        dp_temp = []
        for j in range(len(clean_candidates[i])):
            x = clean_candidates[i][j]
            if x < lower_bound or x > upper_bound:
                dp_temp.append(1)
            else:
                dp_temp.append(0)
        result.append(np.array(dp_temp))
    return np.array(result)


def dq_a(clean_candidates, data):
    dq = [0 for _ in range(3)]

    dq[0] = if_det(clean_candidates, data)
    dq[1] = sd(clean_candidates, data)
    dq[2] = iqr(clean_candidates, data)
    return dq[0] + dq[1] + dq[2]

data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 100])
clean_candidates = [[1, 2],
                    [2, 3],
                    [3, 4],
                    [4, 5],
                    [5, 6],
                    [6, 7],
                    [7, 8],
                    [8, 9],
                    [9, 10],
                    [100, 101]
                    ]
# print(dq_a(clean_candidates, data))
