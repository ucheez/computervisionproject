from ultralytics import YOLO
import pandas as pd
import os

def main():
    # 1. TRAIN
    model = YOLO('yolov8n.pt') 
    print("Starting Custom Training...")
    model.train(data='retail.yaml', epochs=25, imgsz=640, batch=8, name='Retail_Final')

    # 2. EVALUATE WHOLE DATASET
    print("\n--- Training Complete. Running Final Evaluation ---")
    best_model = YOLO('runs/detect/Retail_Final/weights/best.pt')
    results = best_model.predict(source="yolo_dataset/images", conf=0.25, save=True)
    
    # 3. REPORTING
    print(f"Processed {len(results)} images.")
    print(f"Visual results saved to: runs/detect/Retail_Final")
    print("Check 'results.png' in that folder for your Accuracy/Loss charts!")

if __name__ == '__main__':
    main()