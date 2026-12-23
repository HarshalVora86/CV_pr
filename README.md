# Real-Time Computer Vision Pipeline
### OpenCV Filtering, Interactive Tools and YOLO Face Recognition

![Python](https://img.shields.io/badge/Python-3.x-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-green)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)

**Author:** Harshal Vora
**Course:** Deep Learning, Red & White Skill Education (Project PR 2)
**Repository:** https://github.com/HarshalVora86/CV_pr

A single Jupyter Notebook that builds a complete computer vision pipeline. It starts with classical image processing (drawing, geometric transformations, convolution filters), moves to interactive OpenCV tools (mouse, trackbars, video and webcam control), and ends with deep-learning detection and face recognition using YOLOv8.

---

## Demo Video

walkthrough of the notebook, with live webcam demos and verbal explanations of each concept:

**[Watch the project explanation](https://drive.google.com/file/d/1UaHayOldO99q4d6J5e3nsjtpFxA5xKGl/view?usp=sharing)**

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Repository Structure](#repository-structure)
3. [Data and Model Sources](#data-and-model-sources)
4. [Setup](#setup)
5. [How to Use the Notebook](#how-to-use-the-notebook)
6. [Results](#results)
7. [Technique Comparison Matrix](#technique-comparison-matrix)
8. [Key Learnings](#key-learnings)
9. [Limitations and Notes](#limitations-and-notes)
10. [Tools](#tools)

---

## Project Overview

| Task | Topic | What it covers |
|------|-------|----------------|
| **1** | Drawing, Transformations and Convolutions | Lines, shapes and text on canvases and photos. Translation, rotation and scaling with four interpolation flags. Low-pass (average, motion blur) vs high-pass (sharpen, Laplacian) filters, tuned live with trackbars. |
| **2** | Mouse Tools, Video I/O and Webcam | A drag-to-crop tool built on mouse events. Video read/write with MJPG, XVID and mp4v. Webcam property control with `cap.get` and `cap.set`. A live GUI that combines ROI selection, filters, brightness/contrast and recording. |
| **3** | YOLO Object, Person and Face Detection | YOLOv8n on images and live webcam with FPS and latency. Cropped faces from a YOLO face model. Confidence and IoU (NMS) threshold experiments. |
| **4** | YOLO Face Recognition and Pipeline Benchmark | YOLO face detection plus SFace embeddings matched by cosine similarity against a face database. A denoise-before-recognition test. An FPS benchmark of every pipeline stage and a technique comparison matrix. |

Each task ends with a Markdown cell that explains **why** the technique works (convolution and interpolation theory, event-driven programming and codecs, YOLO's single-stage grid design and NMS, and the edge vs cloud trade-offs).

---

## Repository Structure

```
CV_pr/
├── Notebook/
│   ├── CV_PR.ipynb              # main notebook (all 4 tasks)
│   └── CV_PR.html               # HTML export of the notebook
├── data/
│   ├── images/                  # bus.jpg, home.jpg, zidane.jpg, unknown.png
│   ├── videos/                  # samples_data.avi
│   ├── models/                  # model weights (not in the repo, see below)
│   └── faces/                   # face database photos (not in the repo, private)
├── plots/                       # all figures saved by the notebook
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Data and Model Sources

### Input images

| Preview | Image | Used for | Source |
|---------|-------|----------|--------|
| <img src="data/images/bus.jpg" width="110"> | `bus.jpg` | Drawing, YOLO detection, threshold tuning | [Ultralytics sample](https://ultralytics.com/images/bus.jpg) |
| <img src="data/images/home.jpg" width="150"> | `home.jpg` | Transformations, interpolation, convolutions | [OpenCV samples](https://github.com/opencv/opencv/tree/master/samples/data) |
| <img src="data/images/zidane.jpg" width="150"> | `zidane.jpg` | Cropping tool, face detection | [Ultralytics sample](https://ultralytics.com/images/zidane.jpg) |
| | `unknown.png` | Face recognition and denoising test (a photo of the author) | Own photo |

### Video
`data/videos/samples_data.avi` is a sample clip from the [OpenCV samples repository](https://github.com/opencv/opencv/tree/master/samples/data). The webcam is used for the live demos, and this clip is the fallback when no camera is available.

### Models

| Model | Purpose | Source |
|-------|---------|--------|
| `yolov8n.pt` | Object and person detection (COCO, 80 classes) | [Ultralytics](https://github.com/ultralytics/assets/releases), downloads automatically on first use |
| `yolov8n-face.pt` | Face detection | [akanametov/yolo-face](https://github.com/akanametov/yolo-face) (third-party weights) |
| `face_recognition_sface_2021dec.onnx` | 128-number face embeddings | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) |

Face database photos are private and not included. Without `data/faces/`, the notebook still runs, but every face is tagged `Unknown`.

**Licences:** OpenCV sample data is BSD-3-Clause. Ultralytics YOLOv8 is AGPL-3.0 (free for academic use).

---

## Setup

```bash
git clone https://github.com/HarshalVora86/CV_pr.git
cd CV_pr

python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / macOS

pip install -r requirements.txt
```

Then place the files as shown in [Repository Structure](#repository-structure):

1. Download `yolov8n-face.pt` into `data/models/` (`yolov8n.pt` downloads automatically).
2. The SFace model downloads automatically in Task 4.1 (about 38 MB).
3. (Optional) Add 3-5 clear photos per person in `data/faces/<name>/` for face recognition.

---

## How to Use the Notebook

Open `Notebook/CV_PR.ipynb`, select the `.venv` kernel, and run the cells from top to bottom. All paths are relative to the `Notebook/` folder (`../data/...`).

The webcam and mouse cells open separate OpenCV windows:

| Key | Action |
|-----|--------|
| `ESC` | Close the window and continue |
| `P` | Save a screenshot to `plots/` |
| `R` | Reset the crop selection (cropping tool and live GUI) |
| `S` | Start / stop recording (live GUI) |

If no webcam is available, use the video fallback line that is commented in each webcam cell.

---

## Results

### Task 1: Drawing, Transformations and Convolutions

![Drawing](plots/drawing_canvas_annotated.png)
*Shapes and text drawn on a blank canvas (left) and annotated on `bus.jpg` (right).*

![Transformations](plots/drawing_transformations.png)
*Original, translated (100, 50), rotated 45 degrees about the centre, and rotated 30 degrees about the corner.*

![Interpolation enlarge](plots/interpolation_enlarge.png)
*Enlarging 6x. Nearest-neighbour is blocky, linear is smooth, cubic is sharpest.*

![Interpolation shrink](plots/interpolation_shrink.png)
*Shrinking to 25%. `INTER_AREA` gives the cleanest result with no aliasing.*

![Convolution filters](plots/convolution_filters.png)
*Low-pass filters (average blur, motion blur) vs high-pass filters (sharpen, Laplacian edges).*

![Trackbars](plots/trackbar_demo.png)
*Live trackbar window controlling kernel size, rotation angle and scale.*

| Interpolation | Best for | Behaviour |
|---------------|----------|-----------|
| `INTER_NEAREST` | Speed | Copies the closest pixel, blocky when enlarging |
| `INTER_LINEAR` | General use (default) | Averages 4 pixels, smooth, slightly blurry |
| `INTER_CUBIC` | Enlarging | Uses 16 pixels, sharpest but slower |
| `INTER_AREA` | Shrinking | Averages the covered pixels, no aliasing |

### Task 2: Mouse Tools, Video I/O and Webcam

![Cropping tool](plots/cropping_tool.png)
*Mouse cropping tool: drag to draw the box, release to crop and save.*

![Webcam properties](plots/webcam_properties.png)
*Live webcam feed with size, FPS, brightness and contrast overlaid.*

![Live GUI](plots/webcam_gui.png)
*Combined live GUI: ROI selection by mouse, filter choice and brightness/contrast by trackbars, with recording.*

**Codec comparison** (795 frames, 768x576, 10 FPS):

| Codec | File | Size |
|-------|------|------|
| MJPG | `.avi` | 53,684 KB |
| XVID | `.avi` | 11,754 KB |
| mp4v | `.mp4` | 11,731 KB |

MJPG compresses each frame separately, so its files are about 4.6x larger. On the test webcam, width, height, FPS, brightness and contrast read back the same before and after `cap.set`, so the driver either accepted the values or ignored the request.

### Task 3: YOLO Detection

![YOLO detections](plots/yolo_detections.png)
*YOLOv8n detections with class labels and confidence scores.*

![Custom drawing](plots/yolo_custom_drawing.png)
*Custom `cv2` drawing: persons in green, other objects in red.*

![Face detection bus](plots/face_detection_bus.png)
![Face detection zidane](plots/face_detection_zidane.png)
*YOLO face detection with each cropped face and its confidence score.*

![Live YOLO](plots/yolo_live.png)
*Live webcam detection: red boxes for objects and persons, green boxes for faces, with FPS and latency.*

![Threshold sweep](plots/threshold_sweep.png)
*Detections on `bus.jpg` for different confidence and IoU thresholds.*

![NMS demo](plots/nms_demo.png)
*NMS off (`iou=1.0`) vs NMS on (`iou=0.5` and `0.3`) at `conf=0.05`, for objects (top) and faces (bottom).*

| Confidence | Total boxes | Persons | Faces |
|-----------|-------------|---------|-------|
| 0.25 | 6 | 4 | 2 |
| 0.50 | 4 | 3 | 2 |
| 0.75 | 4 | 3 | 2 |

Raising the confidence threshold removes weak detections. Counts did not change across IoU 0.3, 0.5 and 0.7 at `conf=0.25`, because the people in the image are well separated. The NMS demo uses a very low confidence and `iou=1.0` to make the duplicate boxes visible.

### Task 4: Face Recognition and Benchmark

![Face recognition](plots/face_recognition.png)
*YOLO finds each face, SFace turns it into a 128-number embedding, and cosine similarity gives the identity tag and score.*

![Denoising](plots/denoising_comparison.png)
*Clean vs noisy (low-light) vs Gaussian and median pre-filtered frames.*

| Version | Faces found | Best match | Similarity |
|---------|-------------|------------|-----------|
| Clean | 16 | known person | 0.78 |
| Noisy, no filter | 0 | none | none |
| Noisy + Gaussian 5x5 | 2 | known person | 0.56 |
| Noisy + Median 5x5 | 2 | known person | 0.59 |

Low-pass pre-filtering recovered the faces that were lost to noise. Blur also softens fine detail, so a small kernel (3x3 to 5x5) is the safer choice.

![FPS benchmark](plots/fps_benchmark.png)
*FPS of each pipeline stage, measured on the same 100 frames (CPU).*

| Stage | FPS | Latency (ms) |
|-------|-----|--------------|
| Raw capture | 28.9 | 34.6 |
| Denoising (Gaussian 5x5) | 1817.7 | 0.6 |
| YOLO objects | 20.0 | 49.9 |
| YOLO face recognition | 12.1 | 82.4 |

Denoising is almost free, while the two deep-learning stages decide the final frame rate. Face recognition is the slowest because it runs the face detector plus one embedding per face.

---

## Technique Comparison Matrix

![Comparison matrix](plots/comparison_matrix.png)

| Technique | Category | What It Does | Computation Cost | FPS Impact | Best Use Case |
|-----------|----------|--------------|------------------|------------|---------------|
| Drawing | Classical | Draws shapes and labels | Very low | Almost none | Annotating results |
| Transformations | Classical | Moves, turns and resizes images | Low | Small | Resizing before detection |
| Convolutions | Classical | Smooths noise or enhances edges | Low | Small (~1818 FPS) | Denoising before YOLO |
| Mouse tools | Interactive GUI | Selects regions, tunes parameters | Very low | Almost none | Manual ROI selection |
| YOLO object detection | Deep learning | Finds persons and objects | High | Big (~20 FPS) | Surveillance, counting |
| YOLO face recognition | Deep learning | Detects and identifies faces | Highest | Big (~12 FPS) | Access control, attendance |

---

## Key Learnings

- **Convolution** slides a small kernel over the image. Averaging kernels blur (low-pass), and sharpen or Laplacian kernels bring out edges (high-pass).
- **Interpolation** estimates new pixel values when scaling. `INTER_AREA` is best for shrinking, and cubic gives the sharpest enlargement.
- **Event-driven GUIs** use callbacks. The mouse tool reacts to press, move and release events instead of running in a fixed order.
- **YOLO** is a single-stage, anchor-free detector. It predicts boxes and classes in one pass, and **NMS** removes duplicate boxes using the IoU threshold.
- **Face recognition** needs two steps: detect the face, then compare its embedding with a database using cosine similarity and a threshold.
- **Pipeline design:** cheap classical pre-processing plus a nano YOLO model gives the best accuracy-to-compute trade-off on edge devices. Larger models fit a cloud GPU.

---

## Limitations and Notes

- Benchmarks were measured on a CPU, so the FPS values will be higher on a GPU.
- Face recognition accuracy depends on the quality of the database photos. Use clear, front-facing photos.
- Webcam property control (brightness, contrast) depends on the camera driver, and some cameras ignore these requests.
- Model weights and face photos are not stored in the repository. See [Data and Model Sources](#data-and-model-sources).

---

## Tools

Python 3, OpenCV 5.0, Ultralytics YOLOv8, NumPy, Matplotlib, pandas, Jupyter Notebook (VS Code).

---


## Author

**Harshal Vora**

[![GitHub](https://img.shields.io/badge/GitHub-HarshalVora86-181717?logo=github)](https://github.com/HarshalVora86)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Harshal%20Vora-0A66C2?logo=linkedin)](https://www.linkedin.com/in/YOUR-LINKEDIN-ID)

