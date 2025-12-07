import numpy as np
import os
import matplotlib.pyplot as plt
from config import Config

class SatelliteAnalyst:
    def __init__(self):
        print("🛰️  Initializing Satellite Analysis Module...")
        
    def load_data(self):
        """Loads the synthetic bands."""
        try:
            red = np.load(os.path.join(Config.SAT_DIR, "band_red.npy"))
            nir = np.load(os.path.join(Config.SAT_DIR, "band_nir.npy"))
            return red, nir
        except FileNotFoundError:
            print("❌ Error: Satellite data not found. Run setup_data.py first.")
            return None, None

    def calculate_ndvi(self, red, nir):
        """
        Calculates Normalized Difference Vegetation Index.
        Formula: (NIR - Red) / (NIR + Red)
        """
        ndvi = (nir - red) / (nir + red + 1e-10)
        return ndvi

    def detect_stress_hotspots(self, ndvi, threshold=0.3):
        """Identifies areas where forest health is failing."""
        stress_mask = ndvi < threshold
        affected_pixels = np.sum(stress_mask)
        total_pixels = ndvi.size
        severity = (affected_pixels / total_pixels) * 100
        return stress_mask, severity

    def generate_report(self, ndvi, stress_mask, save_path=None):
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 2, 1)
        plt.imshow(ndvi, cmap='RdYlGn')
        plt.title("Forest Health Map (NDVI)")
        plt.colorbar()
        
        plt.subplot(1, 2, 2)
        plt.imshow(stress_mask, cmap='Reds')
        plt.title("ALERT: Stress Hotspots")
        
        if save_path:
            plt.savefig(save_path)
            print(f"📄 Report saved to {save_path}")
        
        plt.show()