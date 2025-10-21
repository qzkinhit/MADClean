import random
import numpy as np
from scipy.special import rel_entr
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import accuracy_score, f1_score
import time
import math
import csv
import ast
import dq_acc
import edis
import error_detect


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


# 把index那一列的元素以概率p用该列的其他元素代替
def dirty(X, index, p):
    for i in range(len(X)):
        X[i] = list(X[i])
    random_elements = random.sample(X, int(p * len(X)))
    for i in range(len(X)):
        if X[i] in random_elements:
            X[i][index] = X[random.randint(0, len(X)-1)][index]
    for i in range(len(X)):
        X[i] = np.array(X[i])
    X = np.array(X)
    return X, random_elements


# 计算SVM的损失函数
def hinge_loss(w, b, X, y, C=1):
    n = X.shape[0]
    distances = 1 - y * (np.dot(X, w) + b)
    if distances < 0:
        distances = 0
    return -C * distances
    # distances[distances < 0] = 0  # max(0, distance)
    # hinge_loss = - C * np.sum(distances)
    # return hinge_loss


# 将x的值转换到0-a之间
def map_to_integers(x, a, b, top):
    if a == b:
        raise ValueError("a and b cannot be the same value.")
    # 映射公式
    y = (x - a) / (b - a) * top
    # 取整并返回
    return int(y)


# 计算值a和b之间的cost
def get_cost(a, b):
    if a == b:
        return 0
    else:
        return 1


# 计算两个分布之间的KL散度
def get_kl(P, Q, top):
    # kl_divergence = np.sum(rel_entr(P, Q))
    P = np.array(P, dtype=np.float64)
    Q = np.array(Q, dtype=np.float64)

    # 添加一个小值 epsilon 以避免除零和对零取对数
    epsilon = 1e-10
    P = np.clip(P, epsilon, None)
    Q = np.clip(Q, epsilon, None)

    # 计算 KL 散度
    kl_div = np.sum(P * np.log(P / Q))
    return map_to_integers(sigmoid(kl_div), 0, 1, top)


def read_data(file_path):
    data, target = [], []
    k = 0
    with open(file_path, mode='r') as file:
        csv_reader = csv.reader(file)
        for row in csv_reader:
            if k != 0:
                data.append([float(value) for value in row][:-1])
                target.append(float(row[-1]))
            k += 1
    data = np.array(data)
    target = np.array(target)
    return data, target


def get_influence_att_index():
    return [3]


def read_list(str):
    return ast.literal_eval(str)


def get_candidates(X_train, influence_att_index, candi_file, indices):
    candi_ori = []
    with open(candi_file, mode='r') as file:
        csv_reader = csv.reader(file)
        for row in csv_reader:
            candi_ori.append(row)
    # 给出每个元组的备选值
    candidates = []
    for i in range(len(influence_att_index)):
        alternative = []
        for j in range(len(X_train)):
            att_i_domain = read_list(candi_ori[indices[j]][influence_att_index[i]])
            alternative.append([float(X_train[j][influence_att_index[i]])] + att_i_domain)
        candidates.append(alternative)
    return candidates


# 输出每个样本的拉格朗日乘子 alpha : 取值范围[-1,1] (纯粹为了打印出来看看)
# 表示样本在SVM中对决策边界的重要性，
# 对于非支持向量的元组，对应的α值为零，表示这些元组对决策边界没有直接影响，
# 支持向量的α值非零，且值越大，表示该样本对决策边界的重要性越高表示
def get_alpha(X_train, svm):
    # 获取支持向量的索引
    support_indices = svm.support_

    # 获取支持向量
    support_vectors = svm.support_vectors_
    dual_coef = svm.dual_coef_
    # 获取每个样本的拉格朗日乘子 : alpha
    alpha = [0 for _ in range(len(X_train))]
    for i in range(len(support_indices)):
        alpha[support_indices[i]] = np.abs(dual_coef[0][i])
    for i in range(len(alpha)):
        alpha[i] = map_to_integers(alpha[i], -1, 1, 2)
    return alpha


def get_data_quality(X_train, influence_att_index, clean_candidates):
    # 获取每个样本的质量函数 : dq
    data_quality = [0 for _ in range(len(X_train))]
    for i in range(len(influence_att_index)):
        data_quality = dq_acc.dq_a(clean_candidates[i], X_train[:, influence_att_index[i]])
    for i in range(len(data_quality)):
        for j in range(1, len(data_quality[i])):
            temp_dq = data_quality[i][0] - data_quality[i][j]
            if temp_dq > 0:
                data_quality[i][j] = temp_dq
            else:
                data_quality[i][j] = 0
        data_quality[i][0] = 0
    return data_quality


def get_clean_cost(X_train, influence_att_index, clean_candidates):
    # get_cost(X_train[i][influence_att_index[0]], clean_candidates[0][i][k])
    clean_cost = [[[1 for _ in range(len(clean_candidates[i][j]))] for j in range(len(clean_candidates[i]))] for i in
                  range(len(clean_candidates))]
    for i in range(len(clean_candidates)):
        for j in range(len(clean_candidates[i])):
            for k in range(len(clean_candidates[i][j])):
                clean_cost[i][j][k] = get_cost(X_train[i][influence_att_index[i]], clean_candidates[i][j][k])
    return clean_cost


def get_hinge_loss(w, b, X_train, y_train, influence_att_index, clean_candidates):
    result_data = [[X_train[i][j] for j in range(len(X_train[i]))] for i in range(len(X_train))]
    result_data = np.array(result_data, dtype=np.float64)
    hinge_loss_res = [[[1 for _ in range(len(clean_candidates[i][j]))] for j in range(len(clean_candidates[i]))] for i in
                  range(len(clean_candidates))]
    for i in range(len(hinge_loss_res)):
        # len(X_train)
        for j in range(len(hinge_loss_res[i])):
            for k in range(len(hinge_loss_res[i][j])):
                result_data[j][influence_att_index[i]] = clean_candidates[i][j][k]
                hinge_loss_res[i][j][k] = hinge_loss(w, b, result_data[j], y_train)
    min_hinge_loss = np.min(hinge_loss_res)
    for i in range(len(hinge_loss_res)):
        for j in range(len(hinge_loss_res[i])):
            for k in range(len(hinge_loss_res[i][j])):
                result_data[j][influence_att_index[i]] = clean_candidates[i][j][k]
                hinge_loss_res[i][j][k] -= min_hinge_loss
    return hinge_loss_res


def get_alpha_indice(alpha):
    C = np.max(alpha)
    C_alpha_index = []
    for i in range(len(alpha)):
        if alpha[i] == C:
            C_alpha_index.append(i)
    return C_alpha_index


def get_overfit_esti(X_train, influence_att_index, clean_candidates):
    result_data = [[X_train[i][j] for j in range(len(X_train[i]))] for i in range(len(X_train))]
    result_data = np.array(result_data, dtype=np.float64)

    mean, cov = edis.get_mean_cov(result_data)

    overfit_esti = [[[1 for _ in range(len(clean_candidates[i][j]))] for j in range(len(clean_candidates[i]))] for i in  range(len(clean_candidates))]
    for i in range(len(overfit_esti)):
        # len(X_train)
        for j in range(len(overfit_esti[i])):
            for k in range(len(overfit_esti[i][j])):
                result_data[j][influence_att_index[i]] = clean_candidates[i][j][k]
                overfit_esti[i][j][k] = edis.compute_gaussian_fitness_x(result_data[j], mean, cov)
    min_overfit_esti = np.min(overfit_esti)
    for i in range(len(overfit_esti)):
        for j in range(len(overfit_esti[i])):
            for k in range(len(overfit_esti[i][j])):
                overfit_esti[i][j][k] -= min_overfit_esti
    return overfit_esti


def get_detect(X_train, influence_att_index):
    detect_all = np.array([0 for _ in range(len(X_train))])
    # 获取每个样本是否检测到错误 是为-1 否则为1
    for i in range(len(influence_att_index)):
        detect = error_detect.detect_score(X_train[:, influence_att_index[i]])
        detect_all += detect
    # 只要有一个特征错误，就需要清洗
    res = [1 if x == len(influence_att_index) else -1 for x in detect_all]

    detect_num = 0
    for i in range(len(res)):
        if res[i] < 0:
            detect_num += 1
    return res, detect_num


def get_hinge_loss(w, b, X_train, y_train, influence_att_index, clean_candidates):
    result_data = [[X_train[i][j] for j in range(len(X_train[i]))] for i in range(len(X_train))]
    result_data = np.array(result_data, dtype=np.float64)
    hinge_loss_res = [[[1 for _ in range(len(clean_candidates[i][j]))] for j in range(len(clean_candidates[i]))] for i in
                  range(len(clean_candidates))]
    for i in range(len(hinge_loss_res)):
        # len(X_train)
        for j in range(len(hinge_loss_res[i])):
            for k in range(len(hinge_loss_res[i][j])):
                result_data[j][influence_att_index[i]] = clean_candidates[i][j][k]
                hinge_loss_res[i][j][k] = hinge_loss(w, b, result_data[j], y_train[j])
    min_hinge_loss = np.min(hinge_loss_res)
    for i in range(len(hinge_loss_res)):
        for j in range(len(hinge_loss_res[i])):
            for k in range(len(hinge_loss_res[i][j])):
                hinge_loss_res[i][j][k] -= min_hinge_loss
    return hinge_loss_res


def give_result(X_train, dp_ca, result_choice, result_c1, result_c2, result_c3, find_data, find_candi, influence_att_index, dp, clean_candidates, clean_cost, detect):
    # 最终清洗的数据
    result_data = [[X_train[i][j] for j in range(len(X_train[i]))] for i in range(len(X_train))]
    result_data = np.array(result_data, dtype=np.float64)

    j1, j2, j3 = dp_ca[1], dp_ca[2], dp_ca[3]
    for i in range(len(result_choice)-2, -1, -1):
        temp_choice, c1, c2, c3 = result_choice[i][j1][j2][j3], result_c1[i][j1][j2][j3], result_c2[i][j1][j2][j3], result_c3[i][j1][j2][j3]
        # choice: 动规+检测; data: 动规; candi: 所有
        result_data[find_data[i]][influence_att_index[0]] = clean_candidates[0][find_candi[i]][temp_choice]
        j1, j2, j3 = j1-c1, j2-c2, j3-c3
        if temp_choice != 0:
            print("第", find_data[i]+1, "个元组 : ", "k = ", temp_choice)
    return result_data


def oddc_dp(X_train, dp_ca, clean_candidates, influence_att_index, alpha, data_quality, clean_cost, hinge_loss_res, overfit_esti, detect):
    # 记录alpha对应的index
    C_alpha_index = get_alpha_indice(alpha)

    result_data = [[X_train[i][j] for j in range(len(X_train[i]))] for i in range(len(X_train))]
    result_data = np.array(result_data, dtype=np.float64)
    max_dq = np.max(data_quality)

    # 重要性高的数据，用贪心算法
    print("Start Greedy Algorithm...")
    data_quality_new, clean_cost_new = 0, 0
    for index in C_alpha_index:
        if detect[index] < 0:
            max_per = 0
            max_k = 0
            max_k_set = []
            for k in range(len(clean_candidates[0][index])):
                if max_dq - data_quality[index][k] == 0:
                    temp_per = (hinge_loss_res[0][index][k] + overfit_esti[0][index][k]) / 0.001
                else:
                    # hinge_loss_res[0][i][k] + overfit_esti[0][i][k]
                    temp_per = (hinge_loss_res[0][index][k] + overfit_esti[0][index][k]) / (max_dq - data_quality[index][k])
                if temp_per > max_per:
                    max_per = temp_per
                    max_k = k
                elif temp_per == max_per:
                    max_k_set.append(k)
                # print(index+1, k, temp_per, data_quality[index][k], clean_candidates[0][index][k])
            if len(max_k_set) > 0:
                max_k = random.sample(max_k_set, 1)[0]
            c2 = data_quality_new + data_quality[index][max_k]
            c3 = clean_cost_new + clean_cost[0][index][max_k]
            if c2 <= dp_ca[2] and c3 <= dp_ca[3]:
                if max_k != 0:
                    print("第", index + 1, "个元组 : ", "k = ", max_k, result_data[index][influence_att_index[0]], "--->", clean_candidates[0][index][max_k])
                data_quality_new, clean_cost_new = c2, c3
                # TODO
                # result_data[index][0] /= 3
                # result_data[index][1] /= 3
                # result_data[index][2] /= 3
                # result_data[index][3] /= 3
                # result_data[index][4] /= 3
                # result_data[index][5] /= 3
                # result_data[index][6] /= 3
                # result_data[index][7] /= 3
                # result_data[index][8] /= 3

                result_data[index][influence_att_index[0]] = clean_candidates[0][index][max_k]


    dp_ca[1], dp_ca[2], dp_ca[3] = 1, dp_ca[2]-data_quality_new, dp_ca[3]-clean_cost_new
    remain_data = []
    remain_index = []
    remain_detect = []
    for i in range(len(X_train)):
        if i not in C_alpha_index:
            remain_data.append(X_train[i])
            remain_index.append(i)
            remain_detect.append(detect[i])
    remain_data = np.array(remain_data, dtype=np.float64)
    detect_num = 0
    for i in range(len(remain_detect)):
        if remain_detect[i] < 0:
            detect_num += 1
    dp_ca[0] = detect_num

    # 初始化dp数组
    dp_shape = tuple(dp_ca[i]+1 for i in range(len(dp_ca)))
    dp = np.zeros(dp_shape, dtype=int)
    result_choice = np.zeros(dp_shape, dtype=int)
    result_c1 = np.zeros(dp_shape, dtype=int)
    result_c2 = np.zeros(dp_shape, dtype=int)
    result_c3 = np.zeros(dp_shape, dtype=int)
    find_data = [0 for _ in range(detect_num)]
    find_candi = [0 for _ in range(detect_num)]

    print("Start Dynamic Programming...")
    detect_index = 0  # dp数组的维度
    for i in range(len(remain_data)):
        if remain_detect[i] < 0:
            for j1 in range(dp_ca[1]):
                c1 = 0
                if j1 >= c1:
                    for j2 in range(dp_ca[2]):
                        for j3 in range(dp_ca[3]):
                            max_loss = 0
                            max_k = 0
                            max_c1 = 0
                            max_c2 = data_quality[remain_index[i]][0]
                            max_c3 = 0
                            for k in range(len(clean_candidates[0][remain_index[i]])):
                                c2 = data_quality[remain_index[i]][k]
                                c3 = clean_cost[0][remain_index[i]][k]
                                if j2 >= c2 and j3 >= c3:
                                    temp_loss = dp[detect_index - 1][j1 - c1][j2 - c2][j3 - c3] + hinge_loss_res[0][remain_index[i]][k]
                                    if temp_loss > max_loss:
                                        max_loss = temp_loss
                                        max_k = k
                                        max_c1 = c1
                                        max_c2 = c2
                                        max_c3 = c3
                            dp[detect_index][j1][j2][j3] = max_loss
                            result_choice[detect_index][j1][j2][j3] = max_k
                            result_c1[detect_index][j1][j2][j3] = max_c1
                            result_c2[detect_index][j1][j2][j3] = max_c2
                            result_c3[detect_index][j1][j2][j3] = max_c3
                            find_data[detect_index] = i
                            find_candi[detect_index] = remain_index[i]
            detect_index += 1
    remain_result = give_result(remain_data, dp_ca, result_choice, result_c1, result_c2, result_c3, find_data, find_candi, influence_att_index, dp, clean_candidates, clean_cost, detect)

    # 贪心和dp的结果合并
    for i in range(len(remain_result)):
        result_data[remain_index[i]] = remain_result[i]
    return result_data


def add_indices(X, indices):
    indices = indices.reshape(len(indices), 1)
    return np.hstack((X, indices))


# 将测试集替换为干净数据
def change_clean(X, indices, file):
    data = []
    k = 0
    with open(file, mode='r') as file:
        csv_reader = csv.reader(file)
        for row in csv_reader:
            if k != 0:
                data.append([float(value) for value in row][:-1])
            k += 1
    data = np.array(data)
    for i in range(len(X)):
        X[i] = data[indices[i]]
    return X


def f1_log(label_type, X_train, y_train, X_test, y_test, svm, metric_res, iter_k, start):
    if label_type == "c":
        y_pred = svm.predict(X_test)
        print("Classification Report:\n", classification_report(y_test, y_pred))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        metric_res += "Classification Report:\n" + str(classification_report(y_test, y_pred))
        metric_res += "Confusion Matrix:\n" + str(confusion_matrix(y_test, y_pred))
        y_train_pred = svm.predict(X_train)
        f1_before = f1_score(y_train, y_train_pred)
        print("\nTrain f1-score :", str(f1_before))
        metric_res += "Train f1-score :\n" + str(f1_before) + "\n"
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        metric_res += "Test accuracy :\n" + str(acc) + "\n"
        metric_res += "Test f1-score :\n" + str(f1) + "\n"
        print(acc, f1)
        incorrect_predictions = [
            (i, X_test[i])
            for i in range(len(y_test))
            if y_pred[i] != y_test[i]
        ]
        # print(incorrect_predictions)
        metri = f1
    elif label_type == "r":
        y_pred = svm.predict(X_train)
        mse = mean_squared_error(y_train, y_pred)
        print("Mean Squared Error:", mse)
        y_pred = svm.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        print("Mean Squared Error:", mse)
        print("R-squared Score:", r2)
        metric_res += "Mean Squared Error:\n" + str(mse) + "\n"
        metric_res += "R-squared Score:\n" + str(r2) + "\n"
        metri = mse
    total_time = time.time() - start
    print("Iteration :", iter_k + 1, "; Time :", total_time, "(s)")
    metric_res += "\n" + "Iteration :" + str(iter_k) + "; Time :" + str(total_time) + "(s)\n"
    return metric_res, metri


def value_importance_appro(alpha, gama=0.5, C=1):
    if alpha >= gama:
        alpha = C
    elif alpha > 0:
        alpha = gama
    return alpha


#  训练模型（打印结果）、按需清洗、重新训练模型（打印结果）
def run(ds, error_type, label_type, path):

    metric_res = "=== Model  结果 ===\n"
    capacity = [600, 100, 500]

    # 数据准备
    X, y = read_data(path + ds + "//" + ds + error_type + ".csv")
    indices = np.arange(X.shape[0])
    record_acc = ""
    for yes in range(1, 5):
        yes += 1
        X_train, X_test, y_train, y_test, train_indices, test_indices = train_test_split(X, y, indices, test_size=0.2, random_state=42)
        X_test = change_clean(X_test, test_indices, path + ds + "//" + ds + "_data_vectorized.csv")

        # 分析（由预实验可以看出，只有个别属性对模型的效果有影响，因此，只对
        # 这些属性进行清洗，属性阈值可以动态评估）
        influence_att_index = get_influence_att_index()
        candidates = get_candidates(X_train, influence_att_index, path + ds + "//" + ds + error_type + "_candidates.csv", train_indices)

        iter_k, max_iter_k = 0, 1
        start = time.time()
        while iter_k < max_iter_k:
            if label_type == "c":
                svm = SVC(kernel='linear')
            elif label_type == "r":
                svm = SVR(kernel='linear')
            svm.fit(X_train, y_train)
            metric_res, metri_before = f1_log(label_type, X_train, y_train, X_test, y_test, svm, metric_res, iter_k, start)

            # 获取模型参数
            w = svm.coef_[0]
            b = svm.intercept_[0]

            # alpha dq kl cost
            # 准备目标函数和约束条件
            alpha_importance = get_alpha(X_train, svm)
            data_quality = get_data_quality(X_train, influence_att_index, candidates)
            clean_cost = get_clean_cost(X_train, influence_att_index, candidates)
            overfit_esti = get_overfit_esti(X_train, influence_att_index, candidates)
            hinge_loss_res = get_hinge_loss(w, b, X_train, y_train, influence_att_index, candidates)
            detect, detect_num = get_detect(X_train, influence_att_index)
            dp_ca = [detect_num] + capacity

            # 动态规划核心算法
            X_train = oddc_dp(X_train, dp_ca, candidates, influence_att_index, alpha_importance, data_quality, clean_cost,
                              hinge_loss_res, overfit_esti, detect)
            svm.fit(X_train, y_train)

            # 记录每一轮的f1结果和时间信息
            metric_res, metri_after = f1_log(label_type, X_train, y_train, X_test, y_test, svm, metric_res, iter_k, start)

            iter_k += 1

        print(error_type, ":", metri_before, metri_after, (metri_after-metri_before)/metri_before)

