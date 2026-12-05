# Example 2: detect objects in a video file

Give the detector a video file; it writes the same video with boxes (H.264 MP4, same frame rate and same number of
frames as the input) and a `detections.json` with the boxes of every frame.

## Run it

On the Kria, in the `examples` folder (build once with `bash cpp/build.sh`):

```bash
sudo bash cpp/detect.sh --source /home/ubuntu/videos/street.mp4
ls yolo26_out/          # street_yolo26s.mp4  detections.json
```

Watch it on the Kria's monitor while it runs (add `--show 1`), or copy the MP4 to your computer:

```bash
scp ubuntu@<kria-ip>:/home/ubuntu/yolo26_amd/examples/yolo26_out/street_yolo26s.mp4 .
```

Python version (same options, same files):

```bash
sudo bash python/detect.sh --source /home/ubuntu/videos/street.mp4 --output yolo26_out_py
```

Any format FFmpeg reads works (MP4, MKV, AVI, MOV ...). Every frame is processed; nothing is skipped, so a video
plays back at its normal speed even if detection runs slower or faster than the video's frame rate.

## What you get

- `yolo26_out/<name>_<model>.mp4`: the video with boxes, class names, scores, and the processing speed in the top left
  corner (turn that text off with `--hud 0`).
- `yolo26_out/detections.json`: one entry per frame (format; the values are only an illustration):

```json
{"frame": 12, "time_s": 0.400, "width": 1280, "height": 720, "detections": [
  {"class_id": 2, "class": "car", "score": 0.87310, "box_xyxy": [512.40, 300.12, 640.88, 380.05]}, ...]}
```

## Useful options

| Option | Default | Meaning |
|---|---|---|
| `--show 1` | 0 | also show the video with boxes on the Kria's monitor (`q` stops) |
| `--max_frames 300` | all | only the first 300 frames |
| `--json 0` | 1 | no `detections.json` |
| `--save_video 0` | 1 | no output video (only `detections.json`) |
| `--hud 0` | 1 | no FPS text on the frames |
| `--conf`, `--classes`, `--model`, `--threads` |  | see [example 5](../05_options/README.md) |

Make a short test clip from photos, if you have no video at hand (ffmpeg is on the board):

```bash
ffmpeg -framerate 3 -pattern_type glob -i '/home/ubuntu/my_photos/*.jpg' \
  -vf "scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2,format=yuv420p" \
  -r 30 -c:v libx264 test_clip.mp4
```

## Checked on our board

Kria KV260, overlay B150, PL clock 99.999 MHz; every run ended with `ENGINE_END ... ERR 0x0`. Test script [`../tests/gate_examples.sh`](../tests/gate_examples.sh) (it writes its logs to `tests/out_<date>/`; the logs of our run are not in this repository). Input: a 199-frame test clip (the 20 test images, 3 per second, letterboxed to 640 x 480, 30 fps, 6.6 s), yolo26s, 4 threads.

| Version | Output video frames | `detections.json` frames | Objects | Processing speed |
|---|---|---|---|---|
| C++ | 199 | 199 | 952 | 42.09 FPS |
| Python | 199 | 199 | 952 | 30.90 FPS |
