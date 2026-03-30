import cv2
import random
from data_loader import DataLoader

# Import your core logic from the simulation folder
from simulation.sensor_health_monitor import SensorHealthMonitor
from simulation.fusion_selector import FusionSelector

def main():
    # 1. Initialize your modules
    loader = DataLoader(dataset_path="data/complete_dataset")
    health_monitor = SensorHealthMonitor()
    fusion_engine = FusionSelector(hysteresis_ticks=3)
    
    # 2. Loop through the dataset
    for i in range(loader.total_frames):
        img, lidar, radar, labels = loader.load_frame(i)
        if img is None:
            break
            
        weather_condition = labels.get("weather", "clear")
        
        # 3. Calculate Sensor Health
        health_scores = health_monitor.compute(img, lidar, radar)
        
        # ==========================================
        # 4. SENSOR FEATURE EXTRACTION (MOCKED)
        # ==========================================
        if len(labels.get("objects", [])) > 0:
            gt_box = labels["objects"][0]["bbox_2d"] # [x1, y1, x2, y2]
        else:
            gt_box = [0, 0, 0, 0]

        cam_box = [b + random.randint(-5, 5) for b in gt_box]
        lidar_box = [b + random.randint(-10, 10) for b in gt_box]
        radar_box = [b + random.randint(-20, 20) for b in gt_box]
        # ==========================================

        # 5. Run Rule-Based Fusion
        active_mode, result = fusion_engine.process_frame(
            health_dict=health_scores,
            weather=weather_condition,
            cam_box=cam_box,
            lidar_box=lidar_box,
            radar_box=radar_box
        )
        
        # 6. Visualization
        fused_box = result["fused_box"]
        
        if sum(fused_box) > 0:
            cv2.rectangle(img, (fused_box[0], fused_box[1]), (fused_box[2], fused_box[3]), (0, 255, 0), 3)
            cv2.putText(img, f"Fusion: {active_mode}", (fused_box[0], fused_box[1] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        hud_text = f"Weather: {weather_condition.upper()} | Mode: {active_mode}"
        cv2.putText(img, hud_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        health_text = f"Health -> Cam: {health_scores['cam']:.2f} | Lid: {health_scores['lid']:.2f} | Rad: {health_scores['rad']:.2f}"
        cv2.putText(img, health_text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Multi-Sensor Fusion System", img)
        
        # Press 'q' to quit
        if cv2.waitKey(50) & 0xFF == ord('q'):
            break
            
    cv2.destroyAllWindows()
    print("Pipeline execution finished.")

if __name__ == "__main__":
    main()