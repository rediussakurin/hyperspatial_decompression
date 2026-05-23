"""Test decompression with actual TeaFarm compressed data."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import h5py
import time
from decompression import load_compressed, decompress, decompress_pca, compute_metrics

# Load compressed file
comp_path = os.path.join(
    os.path.dirname(__file__), '..',
    'hyperspatial_image_compressionfiles', 'compressed (7).mat'
)
print("=== Loading compressed file ===")
meta = load_compressed(comp_path)
print("Method:", meta['method'])
print("Bands:", meta['original_bands'], "->", meta['compressed_bands'])
print("Compressed data shape:", meta['compressed_data'].shape)
print("PCA components shape:", meta['pca_components'].shape)
print("Variance retained:", meta['variance_retained'])
print("Compression ratio:", meta['compression_ratio'])

# Decompress directly (PCA)
print()
print("=== Decompressing (PCA inverse) ===")
t0 = time.time()
recon = decompress_pca(
    meta['compressed_data'],
    meta['pca_components'],
    meta['pca_mean'],
    meta['scaler_mean'],
    meta['scaler_scale'],
)
t1 = time.time()
print("Decompression time: {:.3f}s".format(t1 - t0))
print("Reconstructed shape:", recon.shape)
print("Reconstructed range: [{:.4f}, {:.4f}]".format(recon.min(), recon.max()))

# Load original TeaFarm
print()
print("=== Loading original TeaFarm ===")
tea_path = os.path.join(
    os.path.dirname(__file__), '..', 'dataset', 'TeaFarm', 'Teafarm.mat'
)
with h5py.File(tea_path, 'r') as f:
    orig = np.array(f['data'], dtype=np.float64)
print("Original shape:", orig.shape)
print("Original range: [{:.4f}, {:.4f}]".format(orig.min(), orig.max()))

# Compute metrics
print()
print("=== Quality Metrics ===")
metrics = compute_metrics(orig, recon)
print("PSNR: {:.2f} dB".format(metrics['psnr']))
print("RMSE: {:.6f}".format(metrics['rmse']))
print("MSE:  {:.6f}".format(metrics['mse']))
psnr_arr = np.array(metrics['psnr_per_band'])
rmse_arr = np.array(metrics['rmse_per_band'])
valid = np.isfinite(psnr_arr)
print("Per-band PSNR: [{:.2f}, {:.2f}] dB".format(
    psnr_arr[valid].min(), psnr_arr[valid].max()
))
print("Per-band RMSE: [{:.6f}, {:.6f}]".format(rmse_arr.min(), rmse_arr.max()))

# Test unified decompress
print()
print("=== Testing unified decompress() ===")
recon2, meta2 = decompress(comp_path)
print("Recon2 shape:", recon2.shape)
print("Match with direct call:", np.allclose(recon, recon2, rtol=1e-10))

print()
print("=== DONE ===")
