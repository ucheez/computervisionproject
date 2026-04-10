import os, json, cv2, shutil

# 1. Setup Folders
BASE = os.getcwd()
YOLO_PATH = os.path.join(BASE, "yolo_dataset")
os.makedirs(os.path.join(YOLO_PATH, "images"), exist_ok=True)
os.makedirs(os.path.join(YOLO_PATH, "labels"), exist_ok=True)

def convert(json_p, img_p, out_p):
    with open(json_p) as f:
        data = json.load(f)
    img = cv2.imread(img_p)
    if img is None: return
    h, w, _ = img.shape
    
    with open(out_p, "w") as f_out:
        objs = data.get("objects", data.get("annotations", []))
        for obj in objs:
            # We treat all retail items as one class: 'Product'
            points = obj.get("points", {}).get("exterior", [])
            if len(points) == 2:
                x1, y1, x2, y2 = points[0][0], points[0][1], points[1][0], points[1][1]
                # Normalize for YOLO (0 to 1)
                bw, bh = abs(x2-x1)/w, abs(y2-y1)/h
                xc, yc = ((x1+x2)/2)/w, ((y1+y2)/2)/h
                f_out.write(f"0 {xc} {yc} {bw} {bh}\n")

# 2. Process all images
print("Cleaning and converting dataset...")
img_dir = "data/images"
for img_name in os.listdir(img_dir):
    if img_name.endswith(".jpg"):
        shutil.copy(os.path.join(img_dir, img_name), os.path.join(YOLO_PATH, "images", img_name))
        convert(os.path.join("data/annotations", img_name + ".json"), 
                os.path.join(img_dir, img_name), 
                os.path.join(YOLO_PATH, "labels", img_name.replace(".jpg", ".txt")))

# 3. Create the YAML Map
yaml_content = f"path: {YOLO_PATH}\ntrain: images\nval: images\nnames:\n  0: Product"
with open("retail.yaml", "w") as f:
    f.write(yaml_content)

print("✅ Dataset is clean and ready!")