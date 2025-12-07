import kagglehub
import os
import shutil
from config import Config
from tqdm import tqdm

class TomatoDataEngine:
    def __init__(self):
        # OVERRIDE the default path for this specific script
        self.target_dir = os.path.join(Config.DATA_DIR, "raw_images_tomato")
        print(f"🍅 Initializing Tomato-Only Data Engine...")
        print(f"   Target: {self.target_dir}")

    def setup_data(self):
        print("\n⬇️  Checking PlantVillage Cache...")
        try:
            cache_path = kagglehub.dataset_download("abdallahalidev/plantvillage-dataset")
            
            # Clean Target
            if os.path.exists(self.target_dir):
                shutil.rmtree(self.target_dir)
            os.makedirs(self.target_dir)

            print("   🔍 Filtering for TOMATO + COLOR only...")
            count = 0
            
            with tqdm(desc="   📂 Extracting", unit=" folder") as pbar:
                for root, dirs, files in os.walk(cache_path):
                    # Filter out B&W
                    if "segmented" in root.lower() or "grayscale" in root.lower():
                        continue
                    
                    for d in dirs:
                        # STRICT FILTER: Only Tomato
                        if "tomato" in d.lower():
                            src = os.path.join(root, d)
                            dst = os.path.join(self.target_dir, d)
                            
                            # Ensure Color
                            if "color" in src.lower() or "plantvillage" in src.lower():
                                if not os.path.exists(dst):
                                    shutil.copytree(src, dst)
                                    count += 1
                                    pbar.update(1)
                                    pbar.set_postfix(current=d[:15]+"...")

            print(f"   ✅ Success: Extracted {count} Tomato Categories.")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")

if __name__ == "__main__":
    engine = TomatoDataEngine()
    engine.setup_data()