import os
import cv2
import json
import numpy as np
import glob

class DataLoader:
    def __init__(self, dataset_path="data/complete_dataset"):
        self.dataset_path = dataset_path
        self.images_dir = os.path.join(dataset_path, "images")
        self.lidar_dir = os.path.join(dataset_path, "lidar")
        self.radar_dir = os.path.join(dataset_path, "radar")
        self.labels_dir = os.path.join(dataset_path, "labels")
        
        # Find all available frame IDs based on the image folder
        search_pattern = os.path.join(self.images_dir, "frame_*.jpg")
        self.frame_files = sorted(glob.glob(search_pattern))
        self.total_frames = len(self.frame_files)
        
        print(f"✅ DataLoader initialized. Found {self.total_frames} synchronized frames in {dataset_path}.")

    def get_frame_id_from_path(self, filepath):
        """Extracts the integer ID from 'frame_000123.jpg'"""
        basename = os.path.basename(filepath)
        frame_str = basename.replace("frame_", "").replace(".jpg", "")
        return int(frame_str)

    def load_frame(self, index):
        """Loads all synced modalities for a given index"""
        if index >= self.total_frames:
            return None, None, None, None
            
        img_path = self.frame_files[index]
        frame_id = self.get_frame_id_from_path(img_path)
        
        # Construct exact filenames
        base_name = f"frame_{frame_id:06d}"
        lidar_path = os.path.join(self.lidar_dir, f"{base_name}.npy")
        radar_path = os.path.join(self.radar_dir, f"{base_name}.npy")
        label_path = os.path.join(self.labels_dir, f"{base_name}.json")
        
        # Load Data
        image = cv2.imread(img_path)
        
        try:
            lidar_pts = np.load(lidar_path)
            radar_pts = np.load(radar_path)
        except Exception as e:
            print(f"⚠️ Missing/corrupt .npy arrays for {base_name}: {e}")
            lidar_pts, radar_pts = np.array([]), np.array([])
        
        try:
            with open(label_path, 'r') as f:
                labels = json.load(f)
        except Exception:
            # Fallback if label is missing
            labels = {"weather": "clear", "objects": []}
            
        return image, lidar_pts, radar_pts, labels