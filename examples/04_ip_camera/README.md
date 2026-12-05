# Example 4: live detection from an IP / RTSP camera

Most network cameras send an RTSP stream (some an HTTP MJPEG stream). Give its address to the detector; the picture
with boxes appears in a window on the Kria's monitor.

## Run it

On the Kria, in the `examples` folder (build once with `bash cpp/build.sh`):

```bash
sudo bash cpp/detect.sh --source "rtsp://user:password@192.168.1.64:554/stream1"
```

The exact address depends on the camera maker; the camera's manual or web page gives it. Common forms:

| Camera | Address |
|---|---|
| many ONVIF cameras | `rtsp://user:password@<ip>:554/stream1` |
| Hikvision | `rtsp://user:password@<ip>:554/Streaming/Channels/101` |
| Dahua / Amcrest | `rtsp://user:password@<ip>:554/cam/realmonitor?channel=1&subtype=0` |
| Reolink | `rtsp://user:password@<ip>:554/h264Preview_01_main` |
| HTTP MJPEG | `http://<ip>:<port>/video.mjpg` (or similar) |

Put the address in quotes (it often contains `&` or `?`). Check it first with any player on your computer (VLC:
Media > Open Network Stream). Python version: `sudo bash python/detect.sh --source "rtsp://..."`.

`q` in the window or `Ctrl+C` stops. Add `--record 1` to keep an MP4, `--seconds N` to stop after N seconds,
`--show 0` to run without a monitor.

## How it behaves

- RTSP goes over TCP by default (`--rtsp_tcp 0` for UDP). TCP is more reliable on Wi-Fi.
- If the stream drops, the detector reconnects (up to 5 times by default, `--reconnect N`).
- Frames that arrive while all worker threads are busy are skipped, so the picture stays live instead of lagging.
- Use the camera's sub-stream (lower resolution) when you can: the model works at 512 x 512 anyway, and decoding a
  4K stream on the Kria's Arm CPU costs more time than the detection.

## No IP camera? Try it with a stand-in on the Kria

[`test_stream.sh`](test_stream.sh) turns a video file into a live stream on the Kria itself, using only ffmpeg:

```bash
# terminal 1: an HTTP MJPEG "camera" at http://127.0.0.1:8090/camera.mjpg (loops the video)
bash 04_ip_camera/test_stream.sh http /home/ubuntu/videos/street.mp4

# terminal 2
sudo bash cpp/detect.sh --source http://127.0.0.1:8090/camera.mjpg
```

The ffmpeg server serves one viewer; start it again before the next run.

## Checked on our board

Kria KV260, overlay B150, PL clock 99.999 MHz; every run ended with `ENGINE_END ... ERR 0x0`. Test script [`../tests/gate_examples.sh`](../tests/gate_examples.sh) (it writes its logs to `tests/out_<date>/`; the logs of our run are not in this repository). We have no IP camera. The test used the stand-in above: [`test_stream.sh http`](test_stream.sh) served the
199-frame test clip in a loop as an MJPEG stream at 30 fps on the Kria (`http://127.0.0.1:8090/camera.mjpg`), and the
detector read it for 12 s (yolo26s, 4 threads, window on the monitor):

| Version | Frames shown | FPS | Inference per frame (median) | Skipped while busy |
|---|---|---|---|---|
| C++ | 378 in 12.11 s | 31.21 | 46.6 ms | 38 |
| Python | 300 in 12.30 s | 24.39 | 150.5 ms | 210 |

During the test the ffmpeg stand-in itself encoded MJPEG on the same four Arm cores.
## RTSP checked on our board

A second computer on the same LAN acted as the IP camera: MediaMTX 1.9.3 served an H.264 stream (640 x 480, 30 fps,
the test clip in a loop) over RTSP on TCP with a user name and a password, and the Kria read it with the released
examples (`--source "rtsp://user:password@<camera>:8554/cam"`, yolo26s, 4 threads, 15 s, window on the monitor,
`--record 1`). The stream reached the Kria through an SSH tunnel to that computer, because its firewall had no rule
for port 8554. Both engine checks equal to the reference model, `ENGINE_END ... ERR 0x0` in both runs.

| Version | Frames shown | FPS | Inference per frame (median) | Input to output (median) | Skipped while busy | MP4 frames |
|---|---|---|---|---|---|---|
| C++ | 469 in 15.11 s | 31.05 | 35.3 ms | 36.9 ms | 64 | 451 |
| Python | 390 in 15.12 s | 25.80 | 86.1 ms | 153.3 ms | 373 | 449 |
