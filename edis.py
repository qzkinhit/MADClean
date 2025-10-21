import numpy as np
import matplotlib.pyplot as plt

# 1. 生成数据
def generate_data(dim):
    np.random.seed(42)  # 设置随机种子，保证结果可重复

    # 高斯分布的参数
    mean = np.random.uniform(1, 5, dim)
    cov = np.diag(np.random.uniform(0.5, 1.5, dim))
    size_gaussian = 500

    # 均匀分布的参数
    uniform_min = np.random.uniform(0, 2, dim)
    uniform_max = np.random.uniform(6, 8, dim)
    size_uniform = 500

    # 从高斯分布生成数据
    gaussian_data = np.random.multivariate_normal(mean, cov, size_gaussian)

    # 从均匀分布生成数据
    uniform_data = np.random.uniform(low=uniform_min, high=uniform_max, size=(size_uniform, dim))

    # 合并数据
    data = np.vstack((gaussian_data, uniform_data))
    return data, mean, cov, uniform_min, uniform_max


# 2. 计算高斯分布概率密度
def gaussian_pdf(x, mean, cov):
    dim = len(mean)
    cov_inv = np.linalg.inv(cov + np.eye(dim) * 1e-6)  # 添加正则化项
    diff = x - mean
    exponent = -0.5 * np.dot(np.dot(diff, cov_inv), diff.T)
    denominator = np.sqrt((2 * np.pi) ** dim * np.linalg.det(cov + np.eye(dim) * 1e-6))
    return np.exp(exponent) / max(denominator, 1e-10)  # 确保分母不为零



# 3. 初始化参数
def initialize_gmm_uniform(data):
    np.random.seed(42)

    mean = np.mean(data, axis=0)
    cov = np.cov(data, rowvar=False)
    weight_gaussian = 0.5  # 初始高斯分布权重
    weight_uniform = 1 - weight_gaussian  # 初始均匀分布权重

    # 动态估计均匀分布的范围
    uniform_min = np.min(data, axis=0)
    uniform_max = np.max(data, axis=0)

    return mean, cov, weight_gaussian, weight_uniform, uniform_min, uniform_max


# 4. E步: 计算责任值
def e_step_uniform(data, mean, cov, weight_gaussian, weight_uniform, uniform_min, uniform_max):
    n_samples = data.shape[0]
    responsibilities = np.zeros((n_samples, 2))

    for i in range(n_samples):
        gaussian_prob = weight_gaussian * gaussian_pdf(data[i], mean, cov)
        uniform_prob = weight_uniform / np.prod(uniform_max - uniform_min)

        total_prob = gaussian_prob + uniform_prob

        responsibilities[i, 0] = gaussian_prob / total_prob
        responsibilities[i, 1] = uniform_prob / total_prob

    return responsibilities


# 5. M步: 更新参数
def m_step_uniform(data, responsibilities, uniform_min, uniform_max):
    n_samples, n_features = data.shape

    weight_gaussian = responsibilities[:, 0].sum() / n_samples
    weight_uniform = 1 - weight_gaussian

    mean = np.dot(responsibilities[:, 0], data) / responsibilities[:, 0].sum()
    diff = data - mean
    cov = np.dot(responsibilities[:, 0] * diff.T, diff) / responsibilities[:, 0].sum()

    # 更新均匀分布的范围（动态调整）
    uniform_min = np.min(data, axis=0)
    uniform_max = np.max(data, axis=0)

    return mean, cov, weight_gaussian, weight_uniform, uniform_min, uniform_max


# 6. GMM算法主循环
def fit_gmm_uniform(data, max_iters=100, tol=1e-6):
    mean, cov, weight_gaussian, weight_uniform, uniform_min, uniform_max = initialize_gmm_uniform(data)

    for iteration in range(max_iters):
        responsibilities = e_step_uniform(data, mean, cov, weight_gaussian, weight_uniform, uniform_min, uniform_max)
        new_mean, new_cov, new_weight_gaussian, new_weight_uniform, new_uniform_min, new_uniform_max = m_step_uniform(data, responsibilities, uniform_min, uniform_max)

        if np.allclose(mean, new_mean, atol=tol) and np.allclose(cov, new_cov, atol=tol):
            break

        mean, cov, weight_gaussian, weight_uniform = new_mean, new_cov, new_weight_gaussian, new_weight_uniform
        uniform_min, uniform_max = new_uniform_min, new_uniform_max

    return mean, cov, weight_gaussian, weight_uniform, responsibilities, uniform_min, uniform_max


# 7. 判断数据所属分布
def determine_distribution(data, responsibilities):
    labels = np.argmax(responsibilities, axis=1)
    return labels


# 8. 计算数据对高斯分布的拟合程度
def compute_gaussian_fitness(data, mean, cov):
    fitness_scores = np.array([np.log(gaussian_pdf(x, mean, cov)) for x in data])
    return fitness_scores


def compute_gaussian_fitness_x(x, mean, cov):
    fitness_scores = np.log(max(gaussian_pdf(x, mean, cov), 1e-10))
    return fitness_scores


# 9. 自动确定拟合程度阈值
def determine_threshold(fitness_scores, quantile=0.5):
    return np.quantile(fitness_scores, quantile)


# 10. 判断数据是否服从高斯分布
def check_gaussian_membership(fitness_scores, threshold):
    # 如果对数拟合程度大于阈值，则认为数据点服从高斯分布
    membership = fitness_scores > threshold
    return membership


# 主函数
def main():
    dim = 5  # 数据维度
    data, true_mean, true_cov, true_uniform_min, true_uniform_max = generate_data(dim)

    mean, cov, weight_gaussian, weight_uniform, responsibilities, uniform_min, uniform_max = fit_gmm_uniform(data)

    labels = determine_distribution(data, responsibilities)

    print("混合高斯和均匀分布模型参数：")
    print(f"高斯分布均值：\n{mean}")
    print(f"高斯分布协方差：\n{cov}")
    print(f"高斯分布权重：{weight_gaussian}")
    print(f"均匀分布权重：{weight_uniform}")
    print(f"均匀分布范围：\n最小值：{uniform_min}\n最大值：{uniform_max}")

    # 检查分布判断正确性
    true_labels = np.hstack((np.zeros(500), np.ones(500)))  # 真实标签：0为高斯分布，1为均匀分布
    accuracy = np.mean(labels == true_labels)
    print(f"分布判断准确率：{accuracy * 100:.2f}%")

    # 计算每个数据点对高斯分布的拟合程度
    gaussian_fitness = compute_gaussian_fitness(data, mean, cov)
    # print("每个数据点对高斯分布的拟合程度（对数形式）：")
    # print(gaussian_fitness)

    # 自动确定拟合程度阈值
    threshold = determine_threshold(gaussian_fitness)
    print(f"自动确定的拟合程度阈值：{threshold}")

    # 判断数据是否服从高斯分布
    gaussian_membership = check_gaussian_membership(gaussian_fitness, threshold)
    # print("数据是否服从高斯分布：")
    # print(gaussian_membership)

    # 检查分布判断正确性
    true_labels = np.hstack((np.zeros(500), np.ones(500)))  # 真实标签：0为高斯分布，1为均匀分布
    accuracy = np.mean(gaussian_membership != true_labels)
    print(f"高斯判断准确率：{accuracy * 100:.2f}%")


def get_mean_cov(data):
    mean, cov, weight_gaussian, weight_uniform, responsibilities, uniform_min, uniform_max = fit_gmm_uniform(data)
    return mean, cov


def edis_res(clean_candidates, data):
    # 这里的data应该是X_train
    mean, cov, weight_gaussian, weight_uniform, responsibilities, uniform_min, uniform_max = fit_gmm_uniform(data)
    result = []
    for i in range(len(clean_candidates)):
        dp_temp = []
        for j in range(len(clean_candidates[i])):
            x = clean_candidates[i][j]
            dp_temp.append(compute_gaussian_fitness_x(x, mean, cov))
        result.append(np.array(dp_temp))

if __name__ == "__main__":
    main()

