from ultralytics import YOLO

def main():
    # Load a model
    model = YOLO("yolo11n-pose.pt")    # load a pretrained model

    # Train the model
    results = model.train(
        data=r"/data1/Bsp_Video_Analysis/Stand16/custom_dataset_20_01_2026/data.yaml",  # CORRECTED
        epochs=100,
        imgsz=640,
        device=0  # 0 = first GPU, 'cpu' = force CPU
    )

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()




