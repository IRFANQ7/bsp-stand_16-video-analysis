import os
import json
import shutil
import random
from PIL import Image


def raw_labelme_json_to_yolo_keypoint_4_classes(raw_data_dir):
    """
    Converts JSON generated from labelme annotations into yolo keypoint format
    4 classes(1, class), bounding box coordinates (4), keypoint coordinates (2), visibility (1)

    class_id bbox_x1 bbox_y1 bbox_x2 bbox_y2 kp_x1 kp_y1 v

    Example:
    0 0.764101 0.760163 0.020000 0.020000 0.764101 0.760163 2
    1 0.855564 0.948509 0.020000 0.020000 0.855564 0.948509 2
    2 0.921113 0.844173 0.020000 0.020000 0.921113 0.844173 2
    3 0.813643 0.859079 0.020000 0.020000 0.813643 0.859079 2

    :param raw_data_dir: directory which contains both frames and annotated labelme JSONs
    :return: returns nothing
    """
    for filename in os.listdir(raw_data_dir):
        if not filename.endswith(".json"):
            continue

        json_path = os.path.join(raw_data_dir, filename)
        with open(json_path, "r") as f:
            data = json.load(f)
        print(f"\nProcessing: {filename}")

        image_path = os.path.join(raw_data_dir, data["imagePath"])
        if not os.path.exists(image_path):
            print(f"Missing image for: {filename}")
            continue
        expected_image_name = os.path.splitext(filename)[0] + ".jpg"
        if data["imagePath"] != expected_image_name:
            print(f"[WARNING] In {filename}, imagePath is {data['imagePath']} but expected {expected_image_name}")

        try:
            img = Image.open(image_path)
            img_w, img_h = img.size
        except Exception as e:
            print(f"[SKIP] Cannot open image for {filename}: {e}")
            continue

        label_lines = []
        if not data.get("shapes"):
            print(f"[SKIP] No shapes in {filename}")
            continue

        for shape in data["shapes"]:
            label = shape.get("label")
            if label not in class_list:
                print(f"[SKIP] Label '{label}' not in class_list for {filename}")
                continue

            # points = shape.get("points")
            # if not points or len(points[0]) != 1:
            #     print(f"[SKIP] Invalid or missing points in {filename}")
            #     continue

            class_id = class_list.index(label)
            x, y = shape["points"][0]

            # Create a small bounding box around the keypoint
            box_w = 0.02 * img_w
            box_h = 0.02 * img_h
            x1 = max(0, x - box_w / 2)
            y1 = max(0, y - box_h / 2)
            x2 = min(img_w, x + box_w / 2)
            y2 = min(img_h, y + box_h / 2)

            # YOLO bbox format (normalized)
            xc = ((x1 + x2) / 2) / img_w
            yc = ((y1 + y2) / 2) / img_h
            w = (x2 - x1) / img_w
            h = (y2 - y1) / img_h

            # Normalize keypoint
            kp_x = x / img_w
            kp_y = y / img_h
            visibility = 2

            label_line = f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f} {kp_x:.6f} {kp_y:.6f} {visibility}"
            label_lines.append(label_line)
        if not label_lines:
            print(f"[SKIP] No valid labels found in {filename}")
            continue

        # Write label file
        out_name = os.path.splitext(data["imagePath"])[0] + ".txt"
        out_path = os.path.join(output_label_dir, out_name)
        print(f"\nout_path: {out_path}")
        with open(out_path, "w") as out_file:
            print(f"opening {out_path} successful")
            out_file.write("\n".join(label_lines))
            print(f"Successfully processed file {out_path}")

def split_and_organize_dataset(output_label_dir, raw_data_dir, final_dataset_dir,
                                train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42):
    """
    Splits and organizes dataset for training into train, test & val according to the ratios provided
    :param output_label_dir: directory where the output labels from function raw_labelme_json_to_yolo_keypoint_4_classes has been stored
    :param raw_data_dir: directory which has images and labelme JSONs
    :param final_dataset_dir: directory where final dataset split into train, test, val should be stored
    :param train_ratio: ratio kept for training
    :param val_ratio: ratio kept for validation
    :param test_ratio: ratio kept for testing
    :param seed: random seed used for shuffling the dataset
    :return: returns nothing
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1."

    # Make subdirectories
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(final_dataset_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(final_dataset_dir, split, 'labels'), exist_ok=True)

    # Collect all .txt label files
    all_txt_files = [f for f in os.listdir(output_label_dir) if f.endswith(".txt")]
    random.seed(seed)
    random.shuffle(all_txt_files)

    # Split into train, val, test
    n = len(all_txt_files)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_files = all_txt_files[:n_train]
    val_files = all_txt_files[n_train:n_train + n_val]
    test_files = all_txt_files[n_train + n_val:]

    splits = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }

    for split, files in splits.items():
        for txt_file in files:
            base_name = os.path.splitext(txt_file)[0]
            label_src = os.path.join(output_label_dir, txt_file)
            image_src = os.path.join(raw_data_dir, base_name + ".jpg")

            label_dst = os.path.join(final_dataset_dir, split, 'labels', txt_file)
            image_dst = os.path.join(final_dataset_dir, split, 'images', base_name + ".jpg")

            if os.path.exists(image_src):
                shutil.copy2(image_src, image_dst)
                shutil.copy2(label_src, label_dst)
                print(f"[{split.upper()}] {base_name} → images & labels copied")
            else:
                print(f"[SKIP] Image not found for {base_name}.jpg")


if __name__ == "__main__":

    print(f"running in current directory: {os.getcwd()}")

    #### define input and output directories

    # directory containing annotated images and respective labelme jsons
    raw_data_dir = r"/data1/Bsp_Video_Analysis/Stand16/stand_16_frames_and_annotations"

    # directory to store .txt files of converted yolo keypoint format
    output_label_dir = r"/data1/Bsp_Video_Analysis/Stand16/all_annotations_txt"
    os.makedirs(output_label_dir, exist_ok=True)  # make the directory if does not exist

    final_dataset_dir = r"/data1/Bsp_Video_Analysis/Stand16/custom_dataset_stand_16"


    # define your classes according to annotations
    class_list = ['p1', 'p2']


    # flags wrt to the operations needed to perform
    convert_labelme_to_yolo_4_classes = True
    perform_train_test_split = True

    if convert_labelme_to_yolo_4_classes:
        raw_labelme_json_to_yolo_keypoint_4_classes(raw_data_dir)

    if perform_train_test_split:
        split_and_organize_dataset(
            output_label_dir=output_label_dir,
            raw_data_dir=raw_data_dir,
            final_dataset_dir=final_dataset_dir,
            train_ratio=0.7,
            val_ratio=0.2,
            test_ratio=0.1
        )



