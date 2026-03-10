import pickle
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import datetime
import scipy.io as scio
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import gzip
import psutil
import joblib
from multiprocessing import Array
import ctypes
import os

# 设置缓存目录
CACHE_DIR = 'C:\\data_processing_cache_c'
if not os.path.exists(CACHE_DIR):
    os.makedirs(CACHE_DIR)

# joblib 缓存管理
memory = joblib.Memory(CACHE_DIR, verbose=0)

# 压缩与解压缩函数
def compress_pickle(data, file):
    with gzip.GzipFile(fileobj=file, mode='wb') as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

def decompress_pickle(filename):
    try:
        with gzip.open(filename, 'rb') as f:
            return pickle.load(f)
    except EOFError as e:
        print(f"读取缓存文件 {filename} 出错: {e}")
        return None

# 生成缓存键
def generate_cache_key(data):
    return hashlib.md5(data.tobytes()).hexdigest()

# 创建缓存子文件夹
def create_cache_subfolder(data_name):
    dataset_dir = os.path.join(CACHE_DIR, data_name)
    if not os.path.exists(dataset_dir):
        try:
            os.makedirs(dataset_dir)
        except OSError as e:
            print(f"创建目录 {dataset_dir} 时出错: {e}")
            raise
    return dataset_dir

# 缓存加载和保存
@memory.cache
def load_distance_metric_from_cache(cache_key, dataset_dir):
    cache_path = os.path.join(dataset_dir, f"{cache_key}.pkl.gz")
    if os.path.exists(cache_path):
        return decompress_pickle(cache_path)
    return None

def save_distance_metric_to_cache(cache_key, data, dataset_dir):
    cache_path = os.path.join(dataset_dir, f"{cache_key}.pkl.gz")
    temp_path = f"{cache_path}.tmp"
    try:
        with open(temp_path, 'wb') as temp_file:
            compress_pickle(data, temp_file)
        os.replace(temp_path, cache_path)
    except IOError as e:
        print(f"写入缓存 {cache_key} 时出错: {e}")
        if os.path.exists(temp_path):
            os.remove(temp_path)

# 内存映射共享数组（使用 float32）
def memory_mapped_distance_matrix_shared(data, filename):
    data = data.astype(np.float32)  # 转换为 float32
    distance_matrix = np.abs(data[:, np.newaxis] - data).transpose(2, 0, 1)
    distance_matrix = np.ascontiguousarray(distance_matrix, dtype=np.float32)
    shared_array_base = Array(ctypes.c_float, distance_matrix.size)  # 使用 c_float 对应 float32
    shared_array = np.ctypeslib.as_array(shared_array_base.get_obj())
    shared_array = shared_array.reshape(distance_matrix.shape)
    np.copyto(shared_array, distance_matrix)
    return shared_array

# 计算绝对距离矩阵（使用 float32）
@memory.cache
def distance_metric(data, dataset_dir):
    data = data.astype(np.float32)  # 转换为 float32
    cache_key = generate_cache_key(data)
    cached_data = load_distance_metric_from_cache(cache_key, dataset_dir)
    if cached_data is not None:
        print(f"缓存命中 {cache_key}，使用缓存数据。")
        return cached_data
    distance_matrix = memory_mapped_distance_matrix_shared(data, os.path.join(dataset_dir, f"{cache_key}.mmap"))
    save_distance_metric_to_cache(cache_key, distance_matrix, dataset_dir)
    return distance_matrix

# 计算初始邻域关系矩阵（使用 float32）
def o_l_d(data_label, dataset_dir):
    data_label = data_label.astype(np.float32)  # 转换为 float32
    s_l_dk = data_label.mean(axis=0)
    sigma_l_D = min(np.std(data_label, axis=0))
    distances = distance_metric(data_label, dataset_dir)
    weighted_distances_squared = np.square(distances) * s_l_dk[:, np.newaxis, np.newaxis]
    sum_weighted_distances = np.sum(weighted_distances_squared, axis=0)
    return np.where(np.sqrt(sum_weighted_distances) <= sigma_l_D, 1, 0)

# 计算信息权重（使用 float32）
def informational_weight(data_feature):
    data_feature = data_feature.astype(np.float32)  # 转换为 float32
    n, m = data_feature.shape
    sum_j = data_feature.sum(axis=0)
    p = data_feature / sum_j
    log2_p = np.where(p > 0, np.log2(np.where(p > 0, p, 1e-10)), 0)
    H = -(p * log2_p).sum(axis=0) / np.log2(n)
    one_minus_H = 1 - H
    S = one_minus_H.sum()
    weights = m * one_minus_H / S
    return weights

# 预计算所有特征的加权距离矩阵（使用 float32）
def precompute_weighted_distances(data_feature, weights, dataset_dir):
    data_feature = data_feature.astype(np.float32)  # 转换为 float32
    weights = weights.astype(np.float32)  # 转换为 float32
    n, m = data_feature.shape
    weighted_distances = np.zeros((m, n, n), dtype=np.float32)  # 指定 float32
    for a_idx in range(m):
        data_a = data_feature[:, a_idx]
        weight_a = weights[a_idx]
        D_a = distance_metric(data_a[:, np.newaxis], dataset_dir)[0]
        weighted_distances[a_idx] = (weight_a * D_a) ** 2
    return weighted_distances

# 计算信息加权距离矩阵
def get_distance_matrix(precomputed_distances, feature_indices, sqrt_A):
    M_B_squared = np.sum(precomputed_distances[feature_indices], axis=0)
    return (1 / sqrt_A) * np.sqrt(M_B_squared)

# 计算 λ-ω 条件判别指数
def conditional_discrimination_index(precomputed_distances, weights, lst_RU2, n, P, lamda, sqrt_A):
    M_B = get_distance_matrix(precomputed_distances, [p - 1 for p in P], sqrt_A)
    lst_RU1 = np.where(M_B <= lamda, 1, 0)
    fenzi = np.count_nonzero(lst_RU1)
    fenmu = np.count_nonzero(lst_RU1 * lst_RU2)
    return np.log2(fenzi / fenmu) if fenmu != 0 else 0

# 定义内部重要性函数
def inner_significance(a, A, precomputed_distances, weights, lst_RU2, n, lamda, sqrt_A):
    A_minus_a = [p for p in A if p != a]
    DI_A = conditional_discrimination_index(precomputed_distances, weights, lst_RU2, n, A, lamda, sqrt_A)
    DI_A_minus_a = conditional_discrimination_index(precomputed_distances, weights, lst_RU2, n, A_minus_a, lamda, sqrt_A)
    return DI_A - DI_A_minus_a

# 定义外部重要性函数
def outer_significance(a, B, precomputed_distances, weights, lst_RU2, n, lamda, sqrt_A):
    B_union_a = B + [a]
    DI_B_union_a = conditional_discrimination_index(precomputed_distances, weights, lst_RU2, n, B_union_a, lamda, sqrt_A)
    DI_B = conditional_discrimination_index(precomputed_distances, weights, lst_RU2, n, B, lamda, sqrt_A)
    return DI_B_union_a - DI_B

# 并行计算约简集的函数
def compute_reduction(args):
    precomputed_distances, weights, lst_RU2, n, c_initial, lamda, sqrt_A = args
    inner_sigs = [inner_significance(a, c_initial, precomputed_distances, weights, lst_RU2, n, lamda, sqrt_A) for a in c_initial]
    a0_idx = np.argmax(inner_sigs)
    a0 = c_initial[a0_idx]
    B = [a0]
    c_remaining = [a for a in c_initial if a != a0]
    DI_A = conditional_discrimination_index(precomputed_distances, weights, lst_RU2, n, c_initial, lamda, sqrt_A)
    DI_B = conditional_discrimination_index(precomputed_distances, weights, lst_RU2, n, B, lamda, sqrt_A)

    while DI_B != DI_A and c_remaining:
        outer_sigs = [outer_significance(a, B, precomputed_distances, weights, lst_RU2, n, lamda, sqrt_A) for a in c_remaining]
        if not outer_sigs:
            break
        a_star_idx = np.argmax(outer_sigs)
        a_star = c_remaining[a_star_idx]
        B.append(a_star)
        c_remaining.remove(a_star)
        DI_B = conditional_discrimination_index(precomputed_distances, weights, lst_RU2, n, B, lamda, sqrt_A)

    if len(B) > 1:
        for a in B[:]:
            B_minus_a = [b for b in B if b != a]
            DI_B_minus_a = conditional_discrimination_index(precomputed_distances, weights, lst_RU2, n, B_minus_a, lamda, sqrt_A)
            if DI_B_minus_a == DI_B:
                B.remove(a)
    return lamda, B


if __name__ == '__main__':
    StartTime = datetime.datetime.today()
    print("从 {} 开始NumericalExperiment".format(StartTime))

    data_dict = {
        # 'Birds': ['Birds', 260],  # 645*260已跑
        # 'CAL500': ['CAL500', 68],  # 已跑
        # 'CHD_49': ['CHD_49', 49],  # 555*49已跑
        # 'Emotions': ['Emotions', 72],  # 已跑
        # 'Enron': ['Enron', 1001],  # 1702*1001
        # 'Flags': ['Flags', 19],  # 194*19已跑
        # 'foodtruck': ['foodtruck', 21],  # 已跑
        # 'GnegativeGO': ['GnegativeGO', 1717],  # 1392*1717, 太大，除不尽
        # 'GnegativePseAAC': ['GnegativePseAAC', 440],  # 1392*440跑不了
        # 'GpositiveGO': ['GpositiveGO', 912],  # 519*912已跑
        # 'GpositivePseAAC': ['GpositivePseAAC', 440],  # 519*440已跑
        # 'HumanPseAAC': ['HumanPseAAC', 440],  # 3106*440好像能跑
        # 'Image': ['Image', 294],  # 2000*294跑不了，参数错误
        # 'Movie': ['Movie', 1869],  # 7755*1869，太大, 除不尽
        # 'Natural_Scene': ['Natural_Scene', 294],  # 2000*294跑不了，参数错误
        # 'PlantPseAAC': ['PlantPseAAC', 440],  # 978*440，已跑
        # 'SBU_3DFE': ['SBU_3DFE', 243],  # 2500*243跑不了，参数错误
        # 'Scene': ['Scene', 294],  # 2407*294跑不了，参数错误
        # 'SJAFFE': ['SJAFFE', 243],  # 213*243已跑
        # 'VirusGO': ['VirusGO', 749],  # 207*749已跑
        # 'VirusPseAAC': ['VirusPseAAC', 440],  # 207*440已跑
        # 'Water-quality': ['Water-quality', 16],  # 1060*16已跑
        'Yeast': ['Yeast', 103],  # 2417*103，已跑
        # 'Yeast_alpha': ['Yeast_alpha', 24],  # 已跑
        # 'Yeast_cdc': ['Yeast_cdc', 24],  # 已跑
        # 'Yeast_cold': ['Yeast_cold', 24],  # 已跑
        # 'Yeast_diau': ['Yeast_diau', 24],  # 已跑
        # 'Yeast_dtt': ['Yeast_dtt', 24],  # 已跑
        # 'Yeast_elu': ['Yeast_elu', 24],  # 已跑
        # 'Yeast_heat': ['Yeast_heat', 24],  # 已跑
        # 'Yeast_spo': ['Yeast_spo', 24],  # 已跑
        # 'Yeast_spo5': ['Yeast_spo5', 24],  # 已跑
        # 'Yeast_spoem': ['Yeast_spoem', 24],  # 已跑
        # '3sources_bbc1000': ['3sources_bbc1000', 1000],  # 352已跑
        # '3sources_guardian1000': ['3sources_guardian1000', 1000],  # 302已跑
        # '3sources_inter3000': ['3sources_inter3000', 3000],  # 169出错
        # '3sources_reuters1000': ['3sources_reuters1000', 1000],  # 294已跑
        # 'cleaned_unique_Stackex_coffee': ['cleaned_unique_Stackex_coffee', 1763],  # 225
        # 'Langlog': ['Langlog', 1004],  # 1460
        # 'Medical': ['Medical', 1449],  # 978
        # 'Stackex_chess': ['Stackex_chess', 585]  # 1675*585，参数错误
    }

    for v in data_dict.values():
        result_dict = {}
        StartTime1 = datetime.datetime.today()

        data_name = v[0]
        datafile = "datasets\\" + data_name + ".mat"
        data = scio.loadmat(datafile)
        data_feature = data['features'].astype(np.float32)  # 加载时转换为 float32
        data_label = data['labels'].astype(np.float32)    # 加载时转换为 float32

        # 数据预处理
        transfer = MinMaxScaler()
        data_feature = transfer.fit_transform(data_feature)
        n, m = data_feature.shape
        sqrt_A = np.sqrt(m)

        # 创建缓存子文件夹
        dataset_dir = create_cache_subfolder(data_name)

        # 计算 U/D（使用缓存）
        lst_RU2 = o_l_d(data_label, dataset_dir)
        print('U/D:\n', lst_RU2)

        # 计算信息权重
        weights = informational_weight(data_feature)
        print("信息权重:\n", weights)

        # 预计算所有特征的加权距离矩阵
        precomputed_distances = precompute_weighted_distances(data_feature, weights, dataset_dir)

        lamda_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        c_initial = list(range(1, m + 1))  # 特征索引从1开始

        # 固定 max_workers 为 2，避免过多并行进程
        # max_workers = 3
        max_workers = 1
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            args_list = [(precomputed_distances, weights, lst_RU2, n, c_initial, lamda, sqrt_A) for lamda in lamda_list]
            future_to_lamda = {executor.submit(compute_reduction, args): args[5] for args in args_list}

            for future in as_completed(future_to_lamda):
                lamda, B = future.result()
                print(f'数据集{data_name}在λ为{lamda}下的约简集为：\n', B)
                result_dict[f'{data_name}-{lamda}'] = B

        # 按 λ 排序结果
        sorted_result_dict = {k: result_dict[k] for k in sorted(result_dict.keys(), key=lambda x: float(x.split('-')[-1]))}

        EndTime1 = datetime.datetime.today()
        time_spent = EndTime1 - StartTime1
        hours, remainder = divmod(time_spent.seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        dataset_time = f"{hours:02}:{minutes:02}:{seconds:02}"
        print(f'{data_name}用时：\n', dataset_time)
        print('最终排序后的结果为：\n', sorted_result_dict)

        # 保存结果
        with open(f"约简集/IWCLFS/{data_name}_Dict_ui.pkl", 'wb') as file:
            pickle.dump(sorted_result_dict, file)

    EndTime = datetime.datetime.today()
    print("从 {} 结束NumericalExperiment".format(EndTime))
    print("NumericalExperiment总共花费时长为{}".format(EndTime - StartTime))