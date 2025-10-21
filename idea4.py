import sklearn.metrics
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error
import numpy as np
import csv
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import accuracy_score, f1_score
import time
import ast
import matplotlib.pyplot as plt
from collections import Counter
import dq_acc
import error_detect
from torch.distributions import Categorical
from sklearn.linear_model import SGDClassifier, SGDRegressor


# 定义一个简单的代理回归网络
class SurrogateNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super(SurrogateNet, self).__init__()
        # 第一层：线性层 + BatchNorm + ReLU + Dropout
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.dropout1 = nn.Dropout(p=0.2)

        # 第二层：线性层 + BatchNorm + ReLU + Dropout
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.dropout2 = nn.Dropout(p=0.2)

        # 输出层
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout2(x)

        x = self.fc3(x)
        return x


class PolicyNet(nn.Module):
    # 把一个备选值改为概率
    # 效果差的原因：对于每个样本来说，选择各备选值的矩阵是相同的
    def __init__(self, feature_dim, num_train, hidden_dim=32):
        super(PolicyNet, self).__init__()
        # self.fc1 = [nn.Linear(feature_dim, hidden_dim)]*num_train  # 处理单个候选的特征
        # self.relu = [nn.ReLU()]*num_train
        # self.fc2 = [nn.Linear(hidden_dim, 1)]*num_train  # 计算该候选的得分

        # `layer_config` 是一个列表，每个元素指定层的输入和输出特征数
        self.layers = nn.ModuleList()

        # 创建每一层
        for i in range(num_train):
            self.layers.append(nn.Linear(feature_dim, hidden_dim))
            self.layers.append(nn.ReLU())  # 每层后跟 ReLU 激活函数
            self.layers.append(nn.Linear(hidden_dim, 1))

    def forward(self, x):
        """
        x: (num_train, num_candidates, feature_dim)
        return: (num_train, num_candidates) -> 每个样本对不同候选的选择概率
        """
        num_train, num_candidates, _ = x.shape  # 获取样本数和候选数
        y = torch.randn(num_train, num_candidates)
        for i in range(num_train):
            temp = x[i]
            temp = self.layers[3*i](temp)  # 线性变换
            temp = self.layers[3*i+1](temp)  # 激活
            temp = self.layers[3*i+2](temp)  # 得分 (num_train, num_candidates, 1)
            temp = temp.squeeze(-1)  # 变成 (num_train, num_candidates)
            y[i] = temp
        return F.softmax(y, dim=-1)  # 归一化，得到每个候选的选择概率


def clean_choice(final_selection_indices):
    clean_num, truth_num = 0, 0
    for i in range(len(final_selection_indices)):
        if final_selection_indices[i] == 9:
            print("第", i+1, "个元组 : 真值", )
            truth_num += 1
            clean_num += 1
        elif final_selection_indices[i] != 0:
            # print("第", i+1, "个元组 : k = ", final_selection_indices[i])
            clean_num += 1
    print("总元组数 : ", len(final_selection_indices))
    print("清洗的元组数 : ", clean_num)
    print("选择真值的元组数", truth_num)

    # 统计各值的数目
    counter = Counter(final_selection_indices.numpy().tolist())
    # 提取键和值
    labels, values = zip(*counter.items())
    for i in range(len(values)):
        plt.text(labels[i], values[i]+0.1, str(values[i]), ha='center', fontsize=12)
    # 绘制条形图
    plt.bar(labels, values, color='skyblue')
    plt.xlabel('Value')
    plt.ylabel('Count')
    plt.title('Clean Choice Numbers.')
    # plt.show()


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


def add_indices(X, indices):
    indices = indices.reshape(len(indices), 1)
    return np.hstack((X, indices))


def f1_log(label_type, X_train, y_train, X_test, y_test, X_val, y_val, svm, metric_res, start):
    if label_type == "c":
        y_pred = svm.predict(X_test)
        y_train_pred = svm.predict(X_train)
        y_val_pred = svm.predict(X_val)
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        metric_res += "Confusion Matrix:\n" + str(confusion_matrix(y_test, y_pred))

        f1_train = f1_score(y_train, y_train_pred)
        f1_valid = f1_score(y_val, y_val_pred)
        f1_test = f1_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        rec = sklearn.metrics.recall_score(y_test, y_pred)
        print("Train f1-score :", str(round(f1_train, 4)))
        print("Valid f1-score :", str(round(f1_valid, 4)))
        print("Test f1-score :", str(round(f1_test, 4)))
        print("Accuracy :", str(round(acc, 4)))
        metric_res += "Train f1-score :\n" + str(f1_train) + "\n"
        metric_res += "Valid f1-score :\n" + str(f1_valid) + "\n"
        metric_res += "Test f1-score :\n" + str(f1_test) + "\n"
        metric_res += "Accuracy :\n" + str(acc) + "\n"
        return metric_res, acc, rec, f1_test
    elif label_type == "r":
        y_pred = svm.predict(X_test)
        y_train_pred = svm.predict(X_train)
        y_val_pred = svm.predict(X_val)

        mse_train = mean_squared_error(y_train, y_train_pred)
        mse_val = mean_squared_error(y_val, y_val_pred)
        mse_test = mean_squared_error(y_test, y_pred)
        rmse_test = np.sqrt(mse_test)
        r2 = r2_score(y_test, y_pred)

        print("Train Mean Squared Error:", mse_train)
        print("Valid Mean Squared Error:", mse_val)
        print("Test Mean Squared Error:", mse_test)
        print("R-squared Score:", r2)

        metric_res += "Train Mean Squared Error:\n" + str(mse_train) + "\n"
        metric_res += "Valid Mean Squared Error:\n" + str(mse_val) + "\n"
        metric_res += "Test Mean Squared Error:\n" + str(mse_test) + "\n"
        metric_res += "R-squared Score:\n" + str(r2) + "\n"
        return metric_res, mse_test, rmse_test, r2


def read_list(str):
    return ast.literal_eval(str)


# 将x的值转换到0-a之间
def map_to_integers(x, a, b, top):
    if a == b:
        raise ValueError("a and b cannot be the same value.")
    # 映射公式
    y = (x - a) / (b - a) * top
    # 取整并返回
    return int(y)


def get_influence_att_index():
    return [0]


def get_data_quality(X_train, influence_att_index, clean_candidates):
    # 获取每个样本的质量函数 : dq
    data_quality = [[0 for _ in range(len(clean_candidates[0][i]))] for i in range(len(X_train))]
    for i in range(len(influence_att_index)):
        clean_candidates_inf = [[] for _ in range(len(clean_candidates[i]))]
        for j in range(len(clean_candidates[i])):
            clean_candidates_inf[j] = [clean_candidates[i][j][k][influence_att_index[i]] for k in range(len(clean_candidates[i][j]))]
        data_quality_i = list(dq_acc.dq_a(clean_candidates_inf, X_train[:, influence_att_index[i]]))
        data_quality = [[data_quality[i][j]+data_quality_i[i][j] for j in range(len(data_quality[i]))] for i in range(len(data_quality))]

    for i in range(len(data_quality)):
        for j in range(1, len(data_quality[i])):
            temp_dq = data_quality[i][j] - data_quality[i][0]
            if temp_dq > 0:
                data_quality[i][j] = temp_dq
            else:
                data_quality[i][j] = 0
        data_quality[i][0] = 0
    return data_quality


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


def get_candidates(X_train, influence_att_index, candi_file, indices, X_train_truth):
    candi_ori = []
    with open(candi_file, mode='r') as file:
        csv_reader = csv.reader(file)
        for row in csv_reader:
            candi_ori.append(row)
    # 给出每个元组的备选值
    candidates = []
    for i in range(len(influence_att_index)):
        alternative = []
        inf_idx = influence_att_index[i]
        for j in range(len(X_train)):
            att_i_domain = read_list(candi_ori[indices[j]][inf_idx])
            X_train_j = X_train[j]
            for att_i_domain_idx in range(len(att_i_domain)):
                att_i_domain[att_i_domain_idx] = list(X_train_j[:inf_idx]) + list([att_i_domain[att_i_domain_idx]]) + list(X_train_j[inf_idx+1:])
            alternative.append([list(X_train[j])] + att_i_domain)
            # 尝试直接把真值加进来，看看在有真值的条件下会不会选择真值
            # alternative.append([list(X_train[j])] + att_i_domain + [list(X_train_truth[j])])
            # 只要knn
            # alternative.append([att_i_domain[-1]])
        candidates.append(alternative)
    return candidates


# 跟dp不一样
def get_detect(X_train, influence_att_index):
    detect_all = np.array([0 for _ in range(len(X_train))])
    # 获取每个样本是否检测到错误 是为-1 否则为1
    for i in range(len(influence_att_index)):
        detect = error_detect.detect_score(X_train[:, influence_att_index[i]])
        detect_all += detect
    # 只要有一个特征错误，就需要清洗
    res = [1 if x == len(influence_att_index) else -1 for x in detect_all]
    res = [1 if 0 else -1 for x in detect_all]
    X_detect = []
    for i in range(len(detect_all)):
        if detect_all[i] != len(influence_att_index):
            X_detect.append(X_train[i])

    detect_num = 0
    for i in range(len(res)):
        if res[i] < 0:
            detect_num += 1

    print("错误的元组数为: ", detect_num)
    return res, detect_num


# 越大证明越差
def svm_metric(X, y, svm):
    if label_type == "c":
        y_pred = svm.predict(X)
        metric = 1-f1_score(y, y_pred)
    elif label_type == "r":
        y_pred = svm.predict(X)
        metric = mean_squared_error(y, y_pred)
    return metric


def deep_learning(X_train, X_val, y_train, y_val, candidates, svm, data_quality, alpha, detect, detect_num):
    # ---------------------------
    # 1. 数据准备
    # ---------------------------
    # 训练集：每个样本有多个候选值
    detect_candidates = []
    for i in range(len(detect)):
        if detect[i] < 0:
            detect_candidates.append(candidates[i])
    train_candidates = torch.Tensor(candidates)
    detect_train_candidates = torch.Tensor(detect_candidates)

    feature_num = len(X_train[0])
    train_num = len(X_train)
    candidate_num = len(candidates[0])

    # ---------------------------
    # 2. 定义代理模型与候选选择参数
    # ---------------------------
    # 为每个训练样本定义候选选择 logits（可学习的参数）
    selection_logits = nn.Parameter(torch.zeros(train_num, candidate_num))

    surrogate_model = SurrogateNet(input_dim=feature_num)
    policy_net = PolicyNet(feature_num, detect_num, hidden_dim=32)
    # 外层优化器更新候选选择参数
    outer_optimizer = optim.Adadelta(policy_net.parameters(), lr=0.01)

    # ---------------------------
    # 3. 元学习训练流程
    # ---------------------------
    num_meta_epochs = 100 # 元训练轮数
    start_time = time.time()

    for meta_epoch in range(num_meta_epochs):

        # 1. 计算策略网络输出的候选选择概率
        # print("start", time.time()-start_time)
        selection_probs = policy_net(detect_train_candidates)  # (num_train, K)
        dist = Categorical(selection_probs)  # 构造离散分布 (num_train, num_candi)
        selection_indices = dist.sample()  # 采样一个候选索引 (num_train,)
        selection_indices_train = torch.tensor([0 for _ in range(train_num)])
        j = 0
        for i in range(train_num):
            if detect[i] < 0:
                selection_indices_train[i] = selection_indices[j]
                j += 1
        # print("choose", time.time()-start_time)
        # 2. 选择特征并训练代理模型
        selected_train_features = train_candidates[torch.arange(train_num), selection_indices_train, :]  # 选择对应候选
        svm.fit(selected_train_features.detach().numpy(), y_train ,)
        val_loss = svm_metric(X_val, y_val, svm)
        # print("train model", time.time()-start_time)
        # cons1 : cost
        # 额外的惩罚项，确保至少 80% 的样本倾向于选择第一个候选值
        # print(torch.sum(selection_indices == 0).item() , int(selection_indices.size(0)))
        first_choice_prob = torch.sum(selection_indices == 0).item() / int(selection_indices.size(0))
        cost_penalty = torch.mean(F.relu(0.8 - torch.Tensor([first_choice_prob])))  # 如果比例低于 80%，则施加惩罚
        # print("cost 80%", time.time()-start_time)
        # cons2 : data quality 越大越好
        # 根据数据质量增加给定新的损失
        data_quality_now = [data_quality[i][selection_indices_train[i]] for i in range(len(data_quality))]
        data_quality_penalty = len(data_quality_now) - np.sum(data_quality_now)
        # print("cost dq", time.time()-start_time)
        # cons3 : alpha
        # 根据数据重要性增加给定新的损失
        alpha_now = [alpha[i] if selection_indices_train[i] == 0 else 0 for i in range(len(alpha))]
        alpha_penalty = len(alpha_now) - np.sum(alpha_now)
        # print("cost alpha", time.time()-start_time)
        total_loss = val_loss + 0.01*cost_penalty + 0.001*data_quality_penalty + 0.001*alpha_penalty  # 0.1 为权重系数，可调整

        # 3. 计算奖励（负的验证损失）
        reward = (1-total_loss)*100  # 奖励希望最小化验证损失

        # 4. 计算策略梯度并优化策略网络
        log_probs = dist.log_prob(selection_indices)  # 计算 log π(a|s)
        loss = -log_probs * reward  # REINFORCE 策略梯度损失
        loss.mean().backward()
        # 查看模型参数的梯度
        # for param in policy_net.parameters():
        #     print(param.grad)
        outer_optimizer.step()
        outer_optimizer.zero_grad()
        # print("update model", time.time()-start_time)

    #     print(
    #             f"Meta Epoch {meta_epoch}:  Penalty = {0.01*cost_penalty: .4f}, Penalty = {0.001*data_quality_penalty: .4f}, Penalty = {0.001*alpha_penalty: .4f},Valid Loss = {val_loss:.4f}, Reward = {reward:.4f}, Time = {time.time() - start_time: .4f}")
    #         # todo : 总结一下参数
    print(
        f"Meta Epoch {meta_epoch}:  Penalty = {0.01*cost_penalty + 0.01*data_quality_penalty + 0.01*alpha_penalty: .4f}, Total Loss = {total_loss:.4f}, Time = {time.time() - start_time}")
    # ---------------------------
    # 4. 固定候选选择：获得优化后的训练特征
    # ---------------------------
    final_selection_indices = selection_indices_train  # (num_train,)
    clean_choice(final_selection_indices)

    optimized_train_features_final = torch.stack(
        [train_candidates[i, final_selection_indices[i]] for i in range(len(X_train))], dim=0)
    optimized_train_features_np = optimized_train_features_final.detach().numpy()
    return optimized_train_features_np


def run(ds, error_type, label_type, path):
    X, y = read_data(path + ds + "//" + ds + error_type + ".csv")
    # mix
    # X, y = read_data(path + ds + "//" + error_type + ".csv")
    indices = np.arange(X.shape[0])
    X_train_val, X_test, y_train_val, y_test, train_val_indices, test_indices = train_test_split(X, y, indices, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val, train_indices, val_indices = train_test_split(X_train_val, y_train_val, train_val_indices, test_size=0.25, random_state=42)
    X_train_truth = change_clean(X_train.copy(), train_indices, path + ds + "//" + ds + "_data_vectorized.csv")
    X_val = change_clean(X_val, val_indices, path + ds + "//" + ds + "_data_vectorized.csv")
    X_test = change_clean(X_test, test_indices, path + ds + "//" + ds + "_data_vectorized.csv")
    if label_type == "c":
        svm = SGDClassifier(loss="hinge")
        svm_alpha = SVC(kernel='linear', max_iter=int(1e6))
    elif label_type == "r":
        svm = SGDRegressor(loss="epsilon_insensitive", learning_rate='adaptive')
        svm_alpha = SVR(kernel='linear', max_iter=int(1e5))
    svm_alpha.fit(X_train, y_train)
    influence_att_index = get_influence_att_index()
    candidates = get_candidates(X_train, influence_att_index, path + ds + "//" + ds + error_type + "_candidates.csv",
                                train_indices, X_train_truth)
    # mix
    # candidates = get_candidates(X_train, influence_att_index, path + ds + "//" + error_type + "_candidates.csv", train_indices, X_train_truth)
    data_quality = get_data_quality(X_train, influence_att_index, candidates)
    X_detect, detect_num = get_detect(X_train, influence_att_index)
    alpha = get_alpha(X_train, svm_alpha)

    start = time.time()

    metric_res = ""
    svm.fit(X_train, y_train)
    print("清洗前效果 : ", time.time()-start)
    metric_res, acc_test_before, rec_test_before, f1_test_before = f1_log(label_type, X_train, y_train, X_test, y_test, X_val, y_val, svm, metric_res, start)

    X_train_clean = deep_learning(X_train, X_val, y_train, y_val, candidates[0], svm, data_quality, alpha, X_detect, detect_num)

    svm.fit(X_train_clean, y_train)
    print("清洗后效果 : ")
    metric_res, acc_test_after, rec_test_after, f1_test_after = f1_log(label_type, X_train_clean, y_train, X_test, y_test, X_val, y_val, svm, metric_res, start)

    X_temp = add_indices(X_train_clean, train_indices)
    with open(path + ds + "//" + ds + error_type + "_cleaned_deep.csv", mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(X_temp)
    with open(path + ds + "//" + ds + error_type + '_result_deep.txt', mode='w', encoding='utf-8') as file:
        file.write(metric_res)
    print("|before-after|/before :", (f1_test_after-f1_test_before)/f1_test_before)
    return acc_test_before, acc_test_after, rec_test_before, rec_test_after, f1_test_before, f1_test_after

dataset_list = ["soilmoisture"]
version_list = ["_random_5"]
# version_list = ["random_missing_random_outliers", "random_missing_gauss",
#                 "random_missing_white", "random_outliers_gauss",
#                 "random_outliers_white", "gauss_white",
#                 "system_outliers_random_missing", "system_outliers_random_outliers",
#                 "system_outliers_gauss", "system_outliers_white",
#                 "system_missing_random_missing", "system_missing_random_outliers",
#                 "system_missing_gauss", "system_missing_white", "system_missing_system_outliers"]
# # version_list = ["_random_25"]
dataset_type = {
        "adult": "c",
        "cancer": "c",
        "smartfactory": "c",
        "har": "c",
        "nasa": "r",
        "soilmoisture": "r",
        "skin": "c"
}
yes = 0
while (yes <= 10):
    record_acc = [[] for _ in range(len(dataset_list))]
    record_rec = [[] for _ in range(len(dataset_list))]
    record_f1 = [[] for _ in range(len(dataset_list))]
    for dataset in dataset_list:
        label_type = dataset_type[dataset]
        i = dataset_list.index(dataset)
        record_acc[i].append(dataset)
        record_rec[i].append(dataset)
        record_f1[i].append(dataset)

        for error_type in version_list:
            print(dataset, error_type)
            acc_test_before, acc_test_after, rec_test_before, rec_test_after, f1_test_before, f1_test_after = run(dataset, error_type, label_type, path)
            record_acc[i] += [acc_test_before, acc_test_after, (acc_test_after-acc_test_before)/acc_test_before]
            record_rec[i] += [rec_test_before, rec_test_after, (rec_test_after-rec_test_before)/rec_test_before]
            record_f1[i] += [f1_test_before, f1_test_after, (f1_test_after-f1_test_before)/f1_test_before]
    yes += 1