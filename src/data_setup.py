import kagglehub
import os
import shutil
import numpy as np
from PIL import Image
from config import Config  
from tqdm import tqdm      

class DataEngine:
    def __init__(self):
        print("🔧 Initializing Data Engine...")

    def setup_vision_data(self):
        """Downloads PlantVillage and extracts ALL 'Color' images with a Progress Bar."""
        print("\n⬇️  Downloading PlantVillage Dataset...")
        try:
            cache_path = kagglehub.dataset_download("abdallahalidev/plantvillage-dataset")
            print(f"   ✅ Cached at: {cache_path}")
            
            # Clean Target
            if os.path.exists(Config.RAW_IMG_DIR):
                shutil.rmtree(Config.RAW_IMG_DIR)
            os.makedirs(Config.RAW_IMG_DIR)

            print("   🔍 Scanning and Extracting Images...")
            count = 0
            
            # --- LOADING BAR LOGIC ---
            # We wrap the extraction loop in a TQDM bar
            with tqdm(desc="   📂 Extracting", unit=" folder") as pbar:
                for root, dirs, files in os.walk(cache_path):
                    if "segmented" in root.lower() or "grayscale" in root.lower():
                        continue
                    
                    for d in dirs:
                        # We accept EVERYTHING now (removed filters)
                        src = os.path.join(root, d)
                        dst = os.path.join(Config.RAW_IMG_DIR, d)
                        
                        # Ensure it's a color folder
                        if "color" in src.lower() or "plantvillage" in src.lower():
                            if not os.path.exists(dst):
                                shutil.copytree(src, dst)
                                count += 1
                                
                                # Update the bar and show current folder name
                                pbar.update(1)
                                pbar.set_postfix(current=d[:15]+"...") 

            print(f"   ✅ Vision Data Ready: {count} Categories extracted.")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")

    def generate_synthetic_satellite_data(self):
        """Generates fake Multispectral Tiff files."""
        print("\n🛰️  Generating Synthetic Satellite Data...")
        
        # Simple spinner for generation
        with tqdm(total=2, desc="   🌍 Creating Maps", unit=" band") as pbar:
            width, height = Config.SATELLITE_AREA_SIZE
            
            # 1. Red Band
            red = np.random.normal(0.3, 0.1, (width, height))
            np.save(os.path.join(Config.SAT_DIR, "band_red.npy"), red)
            pbar.update(1)
            
            # 2. NIR Band
            nir = np.random.normal(0.6, 0.1, (width, height))
            # Stress Zone
            nir[200:300, 200:300] = 0.2 
            np.save(os.path.join(Config.SAT_DIR, "band_nir.npy"), nir)
            pbar.update(1)
            
        print("   ✅ Synthetic Satellite Imagery Created.")

if __name__ == "__main__":
    engine = DataEngine()
    engine.setup_vision_data()
    engine.generate_synthetic_satellite_data()