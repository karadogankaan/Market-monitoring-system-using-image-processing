# Real-Time Customer Tracking and Store Analytics with MATLAB

### Key Features

Human Detection: Detects people in video frames using the YOLOv4 object detection model.
Unique ID Assignment: Assigns a unique identification number to each detected person.
Person Tracking: Tracks detected individuals across video frames using Intersection over Union (IoU) based bounding box matching.
Cashier Area Detection: Defines a specific cashier zone and determines whether tracked individuals enter this area.
Customer Counting: Monitors the number of people present in each frame and records the maximum detected customer count.
Customer Stay Duration Analysis: Calculates how long each tracked person remains visible in the video.
Statistical Visualization: Generates graphs showing customer density, cashier area activity, and individual stay durations.
Automated Reporting: Exports customer statistics and individual tracking details into a .txt file.

### Human Detection with YOLOv4

The pre-trained YOLOv4 model with CSP-Darknet53 architecture is integrated into the system.
The model detects objects in video frames, and only detections classified as person are retained.
A confidence threshold of 0.3 is used for detection.
To reduce computational cost, object detection is refreshed every three frames while the previous bounding boxes are reused between detection updates.

### Data Visualization and Reporting

The system generates visual reports containing four different analyses:
Number of customers in the store over time.
Number of customers in the cashier area over time.
Stay duration of the longest-staying customers.
Percentage of customers who visited the cashier area.


## Developed with MATLAB | Computer Vision | YOLOv4 | Customer Analytics
