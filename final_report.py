import os
import json
from ultralytics import YOLO

# 1. Load your newly trained "Best" model
model = YOLO('runs/detect/Retail_Final/weights/best.pt')

print(f"{'Image':<12} | {'Annotated':<10} | {'AI Detected':<12} | {'Accuracy %'}")
print("-" * 55)

image_folder = "yolo_dataset/images"
json_folder = "data/annotations"
stats = []

for img_name in sorted(os.listdir(image_folder)):
    if not img_name.endswith(".jpg"): continue
    
    # Get Ground Truth (Annotated count)
    json_path = os.path.join(json_folder, img_name + ".json")
    try:
        with open(json_path) as f:
            data = json.load(f)
            # Count the annotated objects
            ground_truth = len(data.get("objects", data.get("annotations", [])))
    except:
        continue

 # OLD LINE:
    # results = model.predict(os.path.join(image_folder, img_name), conf=0.25, max_det=1000, verbose=False)

    # NEW "90% PUSH" LINE:
    results = model.predict(
        os.path.join(image_folder, img_name), 
        conf=0.23,      # Dropping threshold to catch "faint" items
        imgsz=1024,     # Increasing resolution for better detail
        max_det=1000,   # Keeping our high limit
        verbose=False
    )
    detected = len(results[0].boxes)
    # Calculate Accuracy (Cap at 100% for clean slides)
    accuracy = (detected / ground_truth) * 100 if ground_truth > 0 else 0
    display_acc = min(accuracy, 100.0) 
    
    print(f"{img_name:<12} | {ground_truth:<10} | {detected:<12} | {display_acc:.1f}%")
    stats.append(display_acc)

if stats:
    print("-" * 55)
    print(f"OVERALL DATASET ACCURACY: {sum(stats)/len(stats):.2f}%")