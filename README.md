# Vehicle speed detection from one camera

**Finds vehicles with Faster R-CNN MobileNetV3 in PyTorch, follows each one, and measures its speed in km/h**

![Animation: the 2021 method and the new version measuring the same simulated traffic, then the 2021 results on 101 real cars](assets/overview.gif)

This is a rebuilt version of a 2021 student project written in MATLAB where we used YOLO v2. The original worked well for most cars, but a few readings were far off. This version finds out why and fixes it.

## What changed

| 2021 version | Problem | New version |
|---|---|---|
| Speed from the first and last box only | A fast car crossed the zone in about 8 frames, so one frame of error changed its speed by 12% | Fits a line through every frame |
| One pixel scale per lane | A car far away moves fewer pixels at the same speed | Converts positions to meters on the road |
| No tracking between frames | Two cars could be joined into one, giving speeds near zero | Follows each vehicle separately |
| One lane at a time, cars only | Missed trucks, buses and motorcycles | All lanes at once, four vehicle types |
| Always gave a speed | Bad readings looked like good ones | Rejects weak tracks and says why |

## How it works

Four known points on the road give a matrix $H$ that turns a pixel $(x, y)$ into a road position $(X, Y)$ in meters. The speed is the median slope over all pairs of positions, so one bad box barely matters.

```math
\begin{bmatrix} X \\ Y \\ 1 \end{bmatrix} \sim H \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}
```

```math
v = 3.6 \cdot \underset{i \lt j}{\mathrm{median}} \; \frac{Y_j - Y_i}{t_j - t_i}
```

## Results

### Real traffic, 2021 measurements

![Measured speed against reference speed for 101 cars, with four broken tracks far below the line](assets/results_2021.png)

The original project measured 101 cars and compared them with a speed sensor in the road.

| Readings | Cars | Average error | RMSE | Within 3 km/h |
|---|---:|---:|---:|---:|
| As recorded | 101 | 11.1% | 9.2 km/h | 51% |
| Four broken tracks removed | 97 | 7.9% | 4.3 km/h | 54% |
| Lanes also recalibrated | 97 | 7.2% | 4.2 km/h | 66% |

The broken tracks span 68 to 292 frames, most likely because two cars were joined. Recalibration always leaves out the car being corrected.

The 2021 report gave RMS values of 1.4 to 2.1 km/h. Those came from a formula error, and the table above has the corrected values.

### Simulated traffic, same detections for both methods

| Method | Average error | RMSE | Within 3 km/h |
|---|---:|---:|---:|
| Original 2021 | 5.9% | 6.6 km/h | 89% |
| **New version** | **1.0%** | **0.5 km/h** | **100%** |

The simulation has 963 vehicles, with noisy boxes, missed frames and lost cars. Conditions are cleaner than on a real road, and the new version **hasn't been tested on real video yet**, so expect larger errors there.

## Quick start

```bash
git clone https://github.com/farizanai/vehicle-speed-detection.git
cd vehicle-speed-detection
pip install -r requirements.txt
```

**Try it without any footage:**

```bash
python -m speedcam.render demo.mp4
python -m speedcam.run demo.mp4 --camera data/example_camera.json --detector motion
```

**Repeat the results above:**

```bash
python -m speedcam.recheck_2021
python -m speedcam.benchmark
python -m pytest
```

**Use your own video:**

```bash
python -m speedcam.run video.mp4 --camera camera.json
```

This saves `speeds.csv` and an annotated video in `results/`.

| Detector | Best for |
|---|---|
| `cnn` (default) | Real video. Faster R-CNN trained on COCO, which downloads on first use. |
| `motion` | A fixed camera with no training needed. Can miss parts of cars that match the road color. |

## Camera setup

Copy `data/example_camera.json` and change it for your camera:

| Setting | Meaning |
|---|---|
| `image_points` | At least four points in the video, in pixels |
| `road_points` | The same points in meters, as across and along the road |
| `lanes` | Left and right edge of each lane, in meters |
| `zone` | Where to measure, in meters along the road |
| `fps` | Optional. Use it if the video file reports the wrong frame rate. |

Accurate road measurements matter most. An error of 5% in length gives an error of 5% in speed.

## Files

```text
speedcam/    the program: detection, tracking, road mapping and speed
data/        the 101 measurements from 2021 and an example camera file
matlab/      the original 2021 code
tests/       automatic checks
docs/        an interactive page; open index.html in a browser
```

## The original project

![Two cars detected by the 2021 MATLAB version, with number plates hidden](assets/original_2021.jpg)

We (Monirul Islam, Fariza Siddiqua, Shuvro Chowdhury and A F M Mahfuzul Kabir) did this project in July 2021 for EEE 312 at BUET. We trained a YOLOv2 detector on about 2,400 labeled car images.

The video and reference speeds come from [this dataset](https://pessoal.dainf.ct.utfpr.edu.br/rminetto/projects/vehicle-speed/), which is free for research use:

> D. C. Luvizon, B. T. Nassu and R. Minetto, "A Video-Based System for Vehicle Speed Measurement in Urban Roadways," *IEEE Transactions on Intelligent Transportation Systems*, 2016.
