"""
高光谱图像解压反演模块

支持三种压缩方法的解压重构：
  - PCA 逆变换 + StandardScaler 逆标准化
  - Band Selection 波段回填 + 光谱维插值（零填充/线性/三次样条）
  - SVD 逆变换

输入：compression.py 输出的 .mat 文件
输出：重构的 (B, H, W) 高光谱数据
"""

import numpy as np
import scipy.io
import h5py
from scipy.interpolate import CubicSpline
from typing import Optional, Tuple, Dict, Any


# ═══════════════════════════════════════════════════════════════════
#  文件加载
# ═══════════════════════════════════════════════════════════════════

def load_compressed(filepath: str) -> Dict[str, Any]:
    """
    加载压缩 .mat 文件，返回包含所有元数据和压缩图像的字典。

    返回的 dict 包含：
      - compressed_data: (k, H, W) numpy array（已转换为 B-first 排列）
      - method: str
      - original_bands: int
      - compressed_bands: int
      - height: int
      - width: int
      - pca_components: (k, B) or None
      - pca_mean: (B,) or None
      - scaler_mean: (B,) or None
      - scaler_scale: (B,) or None
      - svd_components: (k, B) or None
      - selected_indices: np.ndarray (1D) or None
      - variance_retained: float or None
      - compression_ratio: float or None
    """
    try:
        mat = scipy.io.loadmat(filepath)
    except (NotImplementedError, OSError):
        # v7.3 文件用 h5py
        mat = _load_h5(filepath)

    result: Dict[str, Any] = {}

    # ── 图像数据：MATLAB (H,W,k) → Python (k,H,W) ──
    cd = mat.get('compressed_data')
    if cd is None:
        raise KeyError("压缩文件中未找到 'compressed_data' 变量")
    cd = np.array(cd, dtype=np.float64)
    if cd.ndim == 3:
        result['compressed_data'] = np.transpose(cd, (2, 0, 1))  # (k, H, W)
    else:
        raise ValueError(f"compressed_data 维度异常: {cd.shape}")

    # ── 辅助：安全提取标量 ──
    def _scalar(key, default=None):
        v = mat.get(key)
        if v is None:
            return default
        v = np.array(v)
        return float(v.flatten()[0]) if v.size > 0 else default

    def _str(key, default=''):
        v = mat.get(key)
        if v is None:
            return default
        v = np.array(v)
        if v.size == 0:
            return default
        s = str(v.flatten()[0]).strip()
        return s

    def _arr(key):
        v = mat.get(key)
        if v is None:
            return None
        return np.array(v, dtype=np.float64).squeeze()

    def _arr_int(key):
        v = mat.get(key)
        if v is None:
            return None
        return np.array(v, dtype=np.int32).squeeze()

    result['method'] = _str('method')
    result['original_bands'] = int(_scalar('original_bands', 0))
    result['compressed_bands'] = int(_scalar('compressed_bands', result['compressed_data'].shape[0]))
    result['height'] = int(_scalar('height', result['compressed_data'].shape[1]))
    result['width'] = int(_scalar('width', result['compressed_data'].shape[2]))

    # ── 解压变换矩阵 ──
    result['pca_components'] = _arr('pca_components')      # (k, B)
    result['pca_mean'] = _arr('pca_mean')                   # (B,)
    result['scaler_mean'] = _arr('scaler_mean')              # (B,)
    result['scaler_scale'] = _arr('scaler_scale')            # (B,)
    result['svd_components'] = _arr('svd_components')        # (k, B)
    result['selected_indices'] = _arr_int('selected_indices')  # (k,)

    # ── 统计信息 ──
    result['variance_retained'] = _scalar('variance_retained')
    result['compression_ratio'] = _scalar('compression_ratio')

    # 确保 1D 向量真的是 1D
    for key in ['pca_components', 'svd_components']:
        arr = result.get(key)
        if arr is not None and arr.ndim == 1:
            # 单主成分时 squeeze 可能过度，reshape 成 (1, B)
            B = result['original_bands']
            result[key] = arr.reshape(1, B) if B > 0 else arr.reshape(1, -1)

    return result


def _load_h5(filepath: str) -> Dict[str, np.ndarray]:
    """h5py 加载 v7.3 .mat 文件，展平为 scipy 兼容结构。"""
    mat = {}
    with h5py.File(filepath, 'r') as f:
        for key in f.keys():
            obj = f[key]
            if isinstance(obj, h5py.Dataset):
                arr = np.array(obj, dtype=np.float64)
                # 对于字符串引用，尝试读取
                if arr.dtype.kind in ('S', 'U', 'O'):
                    try:
                        refs = obj[0]
                        if hasattr(refs, '__iter__') and not isinstance(refs, str):
                            parts = []
                            for ref in refs:
                                if hasattr(ref, '__iter__') and not isinstance(ref, str):
                                    parts.append(''.join(chr(c[0]) if hasattr(c, '__iter__') else chr(c) for c in ref))
                                else:
                                    parts.append(str(ref))
                            mat[key] = np.array([''.join(parts)])
                        else:
                            mat[key] = np.array([str(refs)])
                    except Exception:
                        mat[key] = arr
                else:
                    mat[key] = arr
            elif isinstance(obj, h5py.Group):
                pass
    return mat


# ═══════════════════════════════════════════════════════════════════
#  PCA 解压
# ═══════════════════════════════════════════════════════════════════

def decompress_pca(
    compressed_data: np.ndarray,   # (k, H, W)
    pca_components: np.ndarray,    # (k, B)
    pca_mean: np.ndarray,          # (B,)
    scaler_mean: np.ndarray,       # (B,)
    scaler_scale: np.ndarray,      # (B,)
) -> np.ndarray:
    """
    PCA 反演重构。

    数学过程：
      1. 将 (k, H, W) 展平为 (H*W, k) 即每行一个像素的 k 维主成分坐标
      2. PCA 逆变换：X_std = X_pca @ components + pca_mean  →  (H*W, B)
      3. 逆标准化：X = X_std * scaler_scale + scaler_mean  →  (H*W, B)
      4. 重组为 (B, H, W)

    返回：
      reconstructed: (B, H, W) 重构后的高光谱数据
    """
    k, H, W = compressed_data.shape
    B = pca_components.shape[1]

    # 确保向量为正确的形状
    pca_mean_1d = np.atleast_1d(pca_mean.squeeze())
    scaler_mean_1d = np.atleast_1d(scaler_mean.squeeze())
    scaler_scale_1d = np.atleast_1d(scaler_scale.squeeze())
    pca_comp_2d = np.atleast_2d(pca_components)  # (k, B)

    # Step 1: (k, H*W) → (H*W, k)
    X_pca = compressed_data.reshape(k, -1).T.astype(np.float64)

    # Step 2: PCA 逆变换  X_pca @ components + mean
    X_std = X_pca @ pca_comp_2d + pca_mean_1d[None, :]   # (H*W, B)

    # Step 3: 逆标准化
    X = X_std * scaler_scale_1d[None, :] + scaler_mean_1d[None, :]  # (H*W, B)

    # Step 4: 重组
    reconstructed = X.T.reshape(B, H, W)
    return reconstructed


# ═══════════════════════════════════════════════════════════════════
#  SVD 解压
# ═══════════════════════════════════════════════════════════════════

def decompress_svd(
    compressed_data: np.ndarray,   # (k, H, W)
    svd_components: np.ndarray,    # (k, B)
) -> np.ndarray:
    """
    SVD 反演重构。

    数学过程：
      1. (k, H, W) → (H*W, k)
      2. X = X_svd @ components  →  (H*W, B)
      3. 重组为 (B, H, W)

    返回：
      reconstructed: (B, H, W)
    """
    k, H, W = compressed_data.shape
    B = svd_components.shape[1]

    svd_comp_2d = np.atleast_2d(svd_components)  # (k, B)

    # Step 1
    X_svd = compressed_data.reshape(k, -1).T.astype(np.float64)
    # Step 2
    X = X_svd @ svd_comp_2d   # (H*W, B)
    # Step 3
    reconstructed = X.T.reshape(B, H, W)
    return reconstructed


# ═══════════════════════════════════════════════════════════════════
#  Band Selection 解压
# ═══════════════════════════════════════════════════════════════════

def decompress_band_selection(
    compressed_data: np.ndarray,       # (k, H, W)
    selected_indices: np.ndarray,      # (k,) 0-based 原始波段索引
    original_bands: int,
    interp_method: str = "cubic",      # "zero" | "linear" | "cubic"
    wavelengths: Optional[np.ndarray] = None,   # (B,) 波长数组，用于插值
) -> np.ndarray:
    """
    波段选择反演重构。

    策略：
      1. 创建 (original_bands, H, W) 全零数组
      2. 将压缩波段填入对应 selected_indices 位置
      3. 对未选中波段进行光谱维插值

    参数：
      interp_method: 插值方式
        - "zero" : 未选中波段填 0
        - "linear": 线性插值（沿光谱维逐像素）
        - "cubic" : 三次样条插值（沿光谱维逐像素），需要 wavelengths

    返回：
      reconstructed: (B, H, W)
    """
    k, H, W = compressed_data.shape
    B = int(original_bands)

    idx = np.array(selected_indices, dtype=np.int32).flatten()
    idx = np.clip(idx, 0, B - 1)

    # 创建全零数组
    reconstructed = np.zeros((B, H, W), dtype=np.float64)

    # 填入选中波段
    for i, band_idx in enumerate(idx):
        if i < k:
            reconstructed[band_idx] = compressed_data[i]

    if interp_method == "zero":
        return reconstructed

    # ── 光谱维逐像素插值 ──
    # 对每个空间位置，沿波段方向插值
    if wavelengths is not None and len(wavelengths) == B:
        wl_full = np.array(wavelengths, dtype=np.float64)
    else:
        wl_full = np.arange(1, B + 1, dtype=np.float64)

    wl_selected = wl_full[idx]
    # 按波长排序用于插值
    sort_idx = np.argsort(wl_selected)
    wl_sorted = wl_selected[sort_idx]

    for y in range(H):
        for x in range(W):
            spec_selected = reconstructed[idx, y, x]  # (k,)
            spec_sorted = spec_selected[sort_idx]       # 按波长排序

            if interp_method == "linear":
                # 线性插值
                recon_spec = np.interp(wl_full, wl_sorted, spec_sorted)
                reconstructed[:, y, x] = recon_spec
            elif interp_method == "cubic":
                # 三次样条插值
                try:
                    cs = CubicSpline(wl_sorted, spec_sorted, extrapolate=True)
                    recon_spec = cs(wl_full)
                    reconstructed[:, y, x] = recon_spec
                except Exception:
                    # 退化为线性
                    reconstructed[:, y, x] = np.interp(wl_full, wl_sorted, spec_sorted)

    return reconstructed


# ═══════════════════════════════════════════════════════════════════
#  统一解压入口
# ═══════════════════════════════════════════════════════════════════

def decompress(
    filepath: str,
    band_interp: str = "cubic",          # 波段选择插值方式
    wavelengths: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    统一解压入口。

    参数：
      filepath: 压缩 .mat 文件路径
      band_interp: 波段选择时的插值方法 ("zero"|"linear"|"cubic")
      wavelengths: 波长数组 (B,)，用于波段选择插值

    返回：
      (reconstructed, metadata)
        reconstructed: (B, H, W) 重构高光谱数据
        metadata: dict 包含 method, original_bands, compressed_bands 等
    """
    meta = load_compressed(filepath)
    method = meta.get('method', '').lower()
    comp_data = meta['compressed_data']

    if method == 'pca':
        reconstructed = decompress_pca(
            comp_data,
            meta['pca_components'],
            meta['pca_mean'],
            meta['scaler_mean'],
            meta['scaler_scale'],
        )
    elif method == 'svd':
        reconstructed = decompress_svd(
            comp_data,
            meta['svd_components'],
        )
    elif method == 'band_selection':
        reconstructed = decompress_band_selection(
            comp_data,
            meta['selected_indices'],
            meta['original_bands'],
            interp_method=band_interp,
            wavelengths=wavelengths,
        )
    else:
        raise ValueError(f"未知压缩方法: {method}，支持: pca, svd, band_selection")

    return reconstructed, meta


# ═══════════════════════════════════════════════════════════════════
#  质量评估指标
# ═══════════════════════════════════════════════════════════════════

def compute_metrics(original: np.ndarray, reconstructed: np.ndarray) -> Dict[str, Any]:
    """
    计算重构质量指标。

    参数：
      original: (B, H, W) 原始数据
      reconstructed: (B, H, W) 重构数据

    返回：
      {'psnr': float, 'rmse': float, 'mse': float,
       'psnr_per_band': ndarray, 'rmse_per_band': ndarray}
    """
    orig = original.astype(np.float64)
    recon = reconstructed.astype(np.float64)

    diff = orig - recon
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))

    data_range = float(orig.max() - orig.min())
    if data_range < 1e-12:
        psnr = float('inf')
    else:
        psnr = float(20.0 * np.log10(data_range / rmse)) if rmse > 0 else float('inf')

    # 逐波段
    B = orig.shape[0]
    mse_per_band = np.array([float(np.mean((orig[b] - recon[b]) ** 2)) for b in range(B)])
    rmse_per_band = np.sqrt(mse_per_band)
    psnr_per_band = np.full(B, float('inf'))
    valid = rmse_per_band > 0
    psnr_per_band[valid] = 20.0 * np.log10(data_range / rmse_per_band[valid])

    return {
        'psnr': psnr,
        'rmse': rmse,
        'mse': mse,
        'psnr_per_band': psnr_per_band.tolist(),
        'rmse_per_band': rmse_per_band.tolist(),
    }


if __name__ == '__main__':
    # 快速自测
    import os
    test_file = os.path.join(
        os.path.dirname(__file__), '..',
        'hyperspatial_image_compressionfiles', 'compressed (7).mat'
    )
    if os.path.exists(test_file):
        print(f"Loading: {test_file}")
        meta = load_compressed(test_file)
        print(f"  Method: {meta['method']}")
        print(f"  Bands: {meta['original_bands']} -> {meta['compressed_bands']}")
        print(f"  Shape: {meta['height']} x {meta['width']}")
        print(f"  Variance retained: {meta.get('variance_retained')}")

        recon, _ = decompress(test_file)
        print(f"  Reconstructed shape: {recon.shape}")
        print(f"  Reconstructed range: [{recon.min():.4f}, {recon.max():.4f}]")
    else:
        print(f"Test file not found: {test_file}")
