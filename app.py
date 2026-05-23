"""
高光谱图像解压反演工具 - Flask 后端
支持 .mat 格式压缩文件上传、解压重构、预览对比、下载。
默认端口 5002。
"""
import os
import io
import uuid
import base64
import numpy as np
import h5py
import scipy.io
from PIL import Image
from flask import Flask, request, jsonify, render_template, send_file

from decompression import (
    load_compressed, decompress, decompress_pca, decompress_svd,
    decompress_band_selection, compute_metrics,
)

app = Flask(__name__)
app.secret_key = os.urandom(24).hex()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

# 内存存储
data_store: dict = {}   # file_id -> {meta, compressed_data, original_data, reconstructed, metrics, ...}


def _flush_old_uploads(keep=10):
    try:
        mat_files = sorted(
            [f for f in os.listdir(UPLOAD_DIR) if f.endswith('.mat')],
            key=lambda f: os.path.getmtime(os.path.join(UPLOAD_DIR, f)),
        )
        for old in mat_files[:-keep]:
            os.remove(os.path.join(UPLOAD_DIR, old))
    except Exception:
        pass


def _load_original_mat(filepath: str) -> np.ndarray:
    """加载原始 .mat 文件（可能为 v5 或 v7.3），返回 (B, H, W)。"""
    try:
        mat = scipy.io.loadmat(filepath)
        for key, val in mat.items():
            if key.startswith('__'):
                continue
            arr = np.array(val, dtype=np.float64)
            if arr.ndim == 3:
                # scipy v5 存为 (H, W, B)，转置为 (B, H, W)
                return np.transpose(arr, (2, 0, 1))
    except (NotImplementedError, OSError):
        pass

    # v7.3
    with h5py.File(filepath, 'r') as f:
        for key in f.keys():
            obj = f[key]
            if isinstance(obj, h5py.Dataset) and len(obj.shape) == 3:
                arr = np.array(obj, dtype=np.float64)
                # h5py 可能是 (B, H, W) 或 (H, W, B)
                # TeaFarm 原始数据是 (B, H, W)
                return arr

    raise ValueError("无法在 .mat 文件中找到 3D 高光谱数据")


def normalize_band(band_2d):
    """单频段 min-max 归一化到 0-255。"""
    bmin, bmax = band_2d.min(), band_2d.max()
    if abs(bmax - bmin) < 1e-12:
        return np.zeros_like(band_2d, dtype=np.uint8)
    return ((band_2d - bmin) / (bmax - bmin) * 255).astype(np.uint8)


def _rgb_base64(data_3d, r_idx, g_idx, b_idx):
    """从 (B, H, W) 数据提取 RGB → base64 PNG。"""
    B = data_3d.shape[0]
    r = min(r_idx, B - 1)
    g = min(g_idx, B - 1)
    b = min(b_idx, B - 1)
    chs = [normalize_band(data_3d[i]) for i in (r, g, b)]
    rgb = np.stack(chs, axis=-1)
    img = Image.fromarray(rgb, mode='RGB')
    buf = io.BytesIO()
    img.save(buf, format='PNG', optimize=True)
    buf.seek(0)
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"


# ═══════════════════════════════════════════════════════════════
#  API 端点
# ═══════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    """上传压缩 .mat 文件，返回元数据。"""
    if 'file' not in request.files:
        return jsonify({'error': '未接收到文件'}), 400

    file = request.files['file']
    fname = file.filename
    if not fname:
        return jsonify({'error': '文件名为空'}), 400

    _flush_old_uploads()
    safe_name = os.path.basename(fname)
    mat_path = os.path.join(UPLOAD_DIR, safe_name)
    file.save(mat_path)

    try:
        meta = load_compressed(mat_path)
        file_id = uuid.uuid4().hex

        data_store[file_id] = {
            'meta': meta,
            'compressed_data': meta['compressed_data'],
            'filepath': mat_path,
            'filename': safe_name,
        }

        return jsonify({
            'file_id': file_id,
            'method': meta['method'],
            'original_bands': meta['original_bands'],
            'compressed_bands': meta['compressed_bands'],
            'height': meta['height'],
            'width': meta['width'],
            'variance_retained': meta.get('variance_retained'),
            'compression_ratio': meta.get('compression_ratio'),
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/decompress', methods=['POST'])
def decompress_image():
    """执行解压重构，返回重构后数据 + 统计。"""
    payload = request.get_json()
    file_id = payload.get('file_id')
    interp = payload.get('interp_method', 'cubic')  # 波段选择插值方式

    stored = data_store.get(file_id)
    if stored is None:
        return jsonify({'error': '文件会话已过期，请重新上传'}), 400

    try:
        reconstructed, meta = decompress(stored['filepath'], band_interp=interp)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    stored['reconstructed'] = reconstructed

    return jsonify({
        'file_id': file_id,
        'method': meta['method'],
        'original_bands': meta['original_bands'],
        'compressed_bands': meta['compressed_bands'],
        'reconstructed_shape': list(reconstructed.shape),
        'reconstructed_min': round(float(reconstructed.min()), 4),
        'reconstructed_max': round(float(reconstructed.max()), 4),
        'interp_method': interp if meta['method'] == 'band_selection' else None,
    })


@app.route('/compare', methods=['POST'])
def compare_with_original():
    """上传原始 .mat 文件，与重构数据对比计算质量指标。"""
    file_id = request.form.get('file_id')
    stored = data_store.get(file_id)
    if stored is None:
        return jsonify({'error': '文件会话已过期，请重新上传'}), 400

    if 'orig_file' not in request.files:
        return jsonify({'error': '未上传原始文件'}), 400

    orig_file = request.files['orig_file']
    orig_path = os.path.join(UPLOAD_DIR, f"orig_{uuid.uuid4().hex[:8]}.mat")
    orig_file.save(orig_path)

    try:
        original = _load_original_mat(orig_path)
    except Exception as e:
        return jsonify({'error': f'无法加载原始文件: {str(e)}'}), 500

    reconstructed = stored.get('reconstructed')
    if reconstructed is None:
        return jsonify({'error': '请先执行解压'}), 400

    if original.shape != reconstructed.shape:
        return jsonify({
            'error': f'形状不匹配: 原始 {original.shape} vs 重构 {reconstructed.shape}'
        }), 400

    stored['original'] = original

    metrics = compute_metrics(original, reconstructed)

    return jsonify({
        'psnr': round(float(metrics['psnr']), 2) if np.isfinite(metrics['psnr']) else None,
        'rmse': round(float(metrics['rmse']), 6),
        'mse': round(float(metrics['mse']), 6),
        'psnr_per_band_min': round(float(np.min([v for v in metrics['psnr_per_band'] if np.isfinite(v)])), 2),
        'psnr_per_band_max': round(float(np.max([v for v in metrics['psnr_per_band'] if np.isfinite(v)])), 2),
        'rmse_per_band_min': round(float(np.min(metrics['rmse_per_band'])), 6),
        'rmse_per_band_max': round(float(np.max(metrics['rmse_per_band'])), 6),
        'shape': list(original.shape),
    })


@app.route('/preview', methods=['POST'])
def preview():
    """生成 RGB 预览图：压缩后数据 vs 重构数据 vs 原始数据。"""
    payload = request.get_json()
    file_id = payload.get('file_id')
    r_idx = int(payload.get('r', 30))
    g_idx = int(payload.get('g', 20))
    b_idx = int(payload.get('b', 10))

    stored = data_store.get(file_id)
    if stored is None:
        return jsonify({'error': '文件会话已过期，请重新上传'}), 400

    result = {}
    meta = stored['meta']

    # 压缩后的数据（从元数据中取）
    comp_data = stored['compressed_data']  # (k, H, W)
    k = comp_data.shape[0]
    cr = min(r_idx, k - 1) if k > 0 else 0
    cg = min(g_idx, k - 1) if k > 0 else 0
    cb = min(b_idx, k - 1) if k > 0 else 0
    result['compressed_rgb'] = _rgb_base64(comp_data, cr, cg, cb)

    # 重构后的数据
    recon = stored.get('reconstructed')
    if recon is not None:
        result['reconstructed_rgb'] = _rgb_base64(recon, r_idx, g_idx, b_idx)
        result['recon_shape'] = list(recon.shape)

    # 原始数据（如果已上传对比）
    orig = stored.get('original')
    if orig is not None:
        result['original_rgb'] = _rgb_base64(orig, r_idx, g_idx, b_idx)

    result['comp_shape'] = list(comp_data.shape)

    return jsonify(result)


@app.route('/spectrum', methods=['POST'])
def spectrum():
    """获取指定像素的三条光谱曲线：原始 / 重构 / 压缩后。"""
    payload = request.get_json()
    file_id = payload.get('file_id')
    x = int(payload.get('x', 0))
    y = int(payload.get('y', 0))

    stored = data_store.get(file_id)
    if stored is None:
        return jsonify({'error': '文件会话已过期，请重新上传'}), 400

    meta = stored['meta']
    H, W = meta['height'], meta['width']

    if x < 0 or x >= W or y < 0 or y >= H:
        return jsonify({'error': f'坐标 ({x},{y}) 超出图像范围 ({W}x{H})'}), 400

    result: dict = {'x': x, 'y': y}

    # ── 重构光谱 ──
    recon = stored.get('reconstructed')
    if recon is not None:
        recon_B = recon.shape[0]
        result['recon_bands'] = list(range(1, recon_B + 1))
        result['recon_spectrum'] = [round(float(v), 6) for v in recon[:, y, x]]

    # ── 压缩后光谱 ──
    comp_data = stored['compressed_data']  # (k, H, W)
    comp_k = comp_data.shape[0]
    method = meta.get('method', '')
    if method == 'band_selection' and meta.get('selected_indices') is not None:
        # 波段选择：用原始波段索引作为 x 轴
        idx = meta['selected_indices'].flatten()
        result['comp_bands'] = [int(i) + 1 for i in idx]
    else:
        # PCA/SVD：用序号
        result['comp_bands'] = list(range(1, comp_k + 1))
    result['comp_spectrum'] = [round(float(v), 6) for v in comp_data[:, y, x]]

    # ── 原始光谱 ──
    orig = stored.get('original')
    if orig is not None:
        orig_B = orig.shape[0]
        result['orig_bands'] = list(range(1, orig_B + 1))
        result['orig_spectrum'] = [round(float(v), 6) for v in orig[:, y, x]]

    result['method'] = method
    return jsonify(result)


@app.route('/download', methods=['POST'])
def download_reconstructed():
    """下载重构后的 .mat 文件。"""
    payload = request.get_json()
    file_id = payload.get('file_id')

    stored = data_store.get(file_id)
    if stored is None:
        return jsonify({'error': '文件会话已过期，请重新上传'}), 400

    recon = stored.get('reconstructed')
    if recon is None:
        return jsonify({'error': '请先执行解压'}), 400

    output_name = f"reconstructed_{file_id[:8]}.mat"
    output_path = os.path.join(UPLOAD_DIR, output_name)

    # 保存为 MATLAB 格式: (H, W, B)
    scipy.io.savemat(
        output_path,
        {'reconstructed_data': np.transpose(recon, (1, 2, 0))},
        do_compression=True,
    )

    return send_file(output_path, as_attachment=True, download_name=output_name)


# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5002, debug=True)
