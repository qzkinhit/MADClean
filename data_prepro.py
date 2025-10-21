import pandas as pd
import numpy as np
import smogn
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline

def load_data(file_path):
    return pd.read_csv(file_path)


def handle_missing_values(df):
    imputer = SimpleImputer(strategy='mean')
    df.iloc[:, :-1] = imputer.fit_transform(df.iloc[:, :-1])
    return df


def detect_and_fix_outliers(df):
    iso_forest = IsolationForest(contamination=0.2, random_state=42)
    outliers = iso_forest.fit_predict(df.iloc[:, :-1])
    df = df[outliers == 1]  # 仅保留正常数据
    return df


def normalize_features(df):
    scaler = MinMaxScaler()
    df.iloc[:, :-1] = scaler.fit_transform(df.iloc[:, :-1])
    return df


def feature_engineering(df):
    categorical_cols = df.select_dtypes(include=['object']).columns
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)  # 独热编码
    df['feature_sum'] = df.iloc[:, :-1].sum(axis=1)  # 组合特征
    return df


def rebalance_data(df, target_col):
    X, y = df.drop(columns=[target_col]), df[target_col]
    oversample = SMOTE(sampling_strategy=0.8, random_state=42)
    undersample = RandomUnderSampler(sampling_strategy=0.8, random_state=42)
    pipeline = Pipeline([('over', oversample), ('under', undersample)])
    X_resampled, y_resampled = pipeline.fit_resample(X, y)
    return pd.concat([X_resampled, y_resampled], axis=1)


import pandas as pd
import smogn

def rebalance_regression_data(df, target_col):
    """
    使用 SMOGN 对回归数据进行采样，自动检查数据结构并返回平衡后的 DataFrame。
    """
    df = df.copy()

    # 1. 检查目标列是否存在
    if target_col not in df.columns:
        raise ValueError(f"目标列 {target_col} 不存在于数据中。")

    # 2. 检查缺失值
    if df.isnull().any().any():
        raise ValueError("❌ 数据中存在缺失值，请先填补或删除。")

    # 3. 目标列必须是数值类型
    if not pd.api.types.is_numeric_dtype(df[target_col]):
        raise ValueError("❌ 目标变量必须是数值类型（连续变量），不能是分类或字符串。")

    # 4. 所有特征必须是数值类型（smogn 不支持 object 类型）
    non_numeric_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(non_numeric_cols) > 0:
        raise ValueError(f"❌ 以下列不是数值类型，请先编码: {list(non_numeric_cols)}")

    # 5. 行数检查：必须满足 k 邻近要求
    if len(df) < 10:
        raise ValueError("❌ 样本量过小，无法进行 SMOGN 重采样（建议 > 10）")
    print(df.dtypes)
    print(df[target_col].describe())
    print(df.isnull().sum())
    df_rebalanced = smogn.smoter(
        data=df.copy().reset_index(drop=True),
        y=target_col,
        rel_thres=0.8,
        rel_method="auto",
        samp_method="extreme",
        k=5,
        under_samp=True
    )

    return df_rebalanced





def preprocess_pipeline(file_path, target_col):
    df = load_data(file_path)
    index_col = "Index"
    # compute_statistics(df, target_col, index_col, "Original Data")
    compute_statistics_r(df, target_col, target_col, "Original Data")
    df = handle_missing_values(df)
    df = detect_and_fix_outliers(df)
    df = normalize_features(df)
    df = feature_engineering(df)
    df = rebalance_regression_data(df, target_col)
    # compute_statistics(df, target_col, "Processed Data")
    compute_statistics_r(df, target_col, target_col, index_col)
    return df


def compute_statistics(df, target_col, index_col, label="Original Data"):
    print(f"\nStatistics for {label}:")
    overall_mean = df.drop(columns=[target_col, index_col]).values.mean()
    overall_var = df.drop(columns=[target_col, index_col]).values.var()
    print(f"Overall Mean: {overall_mean}")
    print(f"Overall Variance: {overall_var}")
    print(f"Sample Count: {df.shape[0]}")
    print(f"Feature Count: {df.shape[1] - 1}")
    print(f"Class Distribution:\n{df[target_col].value_counts(normalize=True)}")
    if df.shape[0] > 1 and df.shape[1] > 2:
        silhouette_avg = silhouette_score(df.iloc[:, :-1], df[target_col])
        print(f"Silhouette Score: {silhouette_avg}")

def compute_statistics_r(df, target_col, index_col, label="Original Data"):
    print(f"\nStatistics for {label}:")
    overall_mean = df.drop(columns=[target_col, index_col]).values.mean()
    overall_var = df.drop(columns=[target_col, index_col]).values.var()
    print(f"Overall Mean: {overall_mean}")
    print(f"Overall Variance: {overall_var}")
    print(f"Sample Count: {df.shape[0]}")
    print(f"Feature Count: {df.shape[1] - 1}")
    print(f"Target Mean:\n{df[target_col].values.mean()}")
    print(f"Target Variance:\n{df[target_col].values.var()}")

