# 🎯 Traffic Sign detection
A test of using the yolo11n model to detect traffic signs in a video.

Model: yolo11n.pt  

Dataset: Indian Traffic Sign Image Dataset URL:https://www.kaggle.com/datasets/dataclusterlabs/indian-sign-board-image-dataset
# 📸 Examples
Video:


https://github.com/user-attachments/assets/97d3234c-cd16-491e-8c85-42ea991bd13a


images:
![val_batch1_pred](https://github.com/user-attachments/assets/40635232-0b66-4be8-aa35-245a51e20077)

# 📊 Training Metrics
<img width="2400" height="1200" alt="results" src="https://github.com/user-attachments/assets/c60e58c0-efdd-410a-a2a8-2134b9de9521" />
<img width="400" height="300" alt="BoxR_curve" src="https://github.com/user-attachments/assets/aa9ada73-6649-4527-8e5d-d2e9e3e75e89" />
<img width="400" height="300" alt="BoxP_curve" src="https://github.com/user-attachments/assets/e588e135-7d2d-4479-a4e9-5f25798cbb01" />
<img width="400" height="300" alt="BoxPR_curve" src="https://github.com/user-attachments/assets/81aa929e-deec-4711-977a-99d66986a3df" />
<img width="400" height="300" alt="BoxF1_curve" src="https://github.com/user-attachments/assets/b9c01c9c-22b7-4979-8b62-df648570d257" />


### The training curves indicate:

📈 The model achieved a final precision of 0.925, recall of 0.705, mAP50 of 0.775 and mAP50-95 of 0.578.
It is possible that due to the reasons related to the Indian Traffic Sign Dataset and the distance of the labeled targets, there are many missed reports and the recall rate is not high.

