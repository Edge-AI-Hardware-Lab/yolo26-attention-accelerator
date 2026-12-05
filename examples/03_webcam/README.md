# Example 3: live detection from a USB webcam

Plug a USB webcam and a monitor into the Kria; the detector shows the camera picture with boxes in a window on that
monitor, live.

## Before you start

- A USB (UVC) webcam. We used a Logitech C270 at 640 x 480, 30 frames per second.
- A monitor on the Kria's HDMI or DisplayPort, showing the Ubuntu desktop or its login screen (the window goes to
  display `:0`; `detect.sh` finds the right X authority by itself).
- Check that the camera is seen: `v4l2-ctl --list-devices` (it is usually `/dev/video0`).

## Run it

On the Kria, in the `examples` folder (build once with `bash cpp/build.sh`):

```bash
sudo bash cpp/detect.sh --source /dev/video0
```

Press `q` (or `Esc`) in the window to stop, or `Ctrl+C` in the terminal. The window shows the boxes, the frames per
second and the number of objects. To run for a fixed time and keep a recording:

```bash
sudo bash cpp/detect.sh --source /dev/video0 --seconds 30 --record 1      # yolo26_out/camera_yolo26s.mp4
```

Full screen: `--fullscreen 1`. Started over SSH without a monitor: add `--show 0` (the console prints the progress
every 30 frames).

Python version:

```bash
sudo bash python/detect.sh --source /dev/video0
```

If the Python OpenCV of your image was built without window support, the Python version says so and continues
without the window (`--record 1` still records); the C++ version uses the system OpenCV, which has it.

## What to expect

With `yolo26s` the board processes about 50 frames per second (example 8), so a 30 FPS webcam is the limit: in our
45-second run with a C270 the window showed a median of 29 frames per second, with 33 ms from the camera frame to the
window (median). Frames that arrive while all worker threads are busy are skipped (the count is printed at the end as
`skipped while busy`), so the picture never lags behind.

## Useful options

| Option | Default | Meaning |
|---|---|---|
| `--cam_w 1280 --cam_h 720` | 640 x 480 | camera resolution (the camera must support it) |
| `--cam_fps 15` | 30 | camera frame rate |
| `--seconds 60` | until `q` | stop after 60 seconds |
| `--record 1` | 0 | also write an MP4 (real-time speed) to `--output` |
| `--fullscreen 1` | 0 | full-screen window |
| `--show 0` | 1 | no window |
| `--conf`, `--classes`, `--model`, `--threads` |  | see [example 5](../05_options/README.md) |

## Checked on our board

Kria KV260, overlay B150, PL clock 99.999 MHz; every run ended with `ENGINE_END ... ERR 0x0`. Test script [`../tests/gate_examples.sh`](../tests/gate_examples.sh) (it writes its logs to `tests/out_<date>/`; the logs of our run are not in this repository). Logitech C270 on `/dev/video0`, 640 x 480 at 30 fps, yolo26s, 4 threads, 15 s, window on the Kria's monitor.
The camera faced the ceiling, so these runs show that the example opens the camera and runs, not what it detects.

| Version | Frames shown | FPS | Inference per frame (median) | Camera to window (median) | Skipped while busy |
|---|---|---|---|---|---|
| C++ | 447 in 15.11 s | 29.59 | 32.2 ms | 32.3 ms | 0 |
| Python (OpenCV 4.11 with Qt window support on our image) | 442 in 15.08 s | 29.31 | 51.0 ms | 51.6 ms | 1 |
