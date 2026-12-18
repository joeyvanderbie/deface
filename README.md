[![PyPI](https://img.shields.io/pypi/v/deface)](https://pypi.org/project/deface/) [![GitHub Workflow Status](https://img.shields.io/github/actions/workflow/status/ORB-HD/deface/python-publish.yml)](https://github.com/ORB-HD/deface/actions)

# `deface`: Video anonymization by face detection

`deface` is a simple command-line tool for automatic anonymization of faces in videos or photos.
It works by first detecting all human faces in each video frame and then applying an anonymization filter (blurring or black boxes) on each detected face region.
In videos, faces are tracked over frames, so that faces which the detector misses for a few frames are still anonymized (see [Face tracking in videos](#face-tracking-in-videos)).
By default all audio tracks are discarded as well.


Original frame | `deface` output (using default options)
:--:|:--:
![examples/city.jpg](examples/city.jpg) | ![$ deface examples/city.jpg](examples/city_anonymized.jpg)


## Installation

`deface` supports all commonly used operating systems (Linux, Windows, MacOS), but it requires using a command-line shell such as bash. There are currently no plans of creating a graphical user interface.

The recommended way of installing `deface` is via the `pip` package manager. This requires that you have Python 3.6 or later installed on your system. It is recommended to set up and activate a new [virtual environment](https://realpython.com/python-virtual-environments-a-primer/) first. Then you can install the latest release of `deface` and all necessary dependencies by running:

    $ python3 -m pip install deface

Alternatively, if you want to use the latest (unreleased) revision directly from GitHub, you can run:

    $ python3 -m pip install 'git+https://github.com/ORB-HD/deface'

This will only install the dependencies that are strictly required for running the tool. If you want to speed up processing by enabling hardware acceleration, you will need to manually install additional packages, see [Hardware acceleration](#hardware-acceleration)


## Usage

### Quick start

If you want to try out anonymizing a video using the default settings, you just need to supply the path to it. For example, if the path to your test video is `myvideos/vid1.mp4`, run:

    $ deface myvideos/vid1.mp4

This will write the the output to the new video file `myvideos/vid1_anonymized.mp4`.
Face tracking is enabled by default for videos; see [Face tracking in videos](#face-tracking-in-videos) for how to tune or disable it.

### Live capture demo

If you have a camera (webcam) attached to your computer, you can run `deface` on the live video input by calling it with the `cam` argument instead of an input path:

    $ deface cam

This is a shortcut for `$ deface --preview '<video0>'`, where `'<video0>'` (literal) is a  camera device identifier. If you have multiple cameras installed, you can try `'<videoN>'`, where `N` is the index of the camera (see [imageio-ffmpeg docs](https://imageio.readthedocs.io/en/stable/format_ffmpeg.html)).

### CLI usage and options summary

To get an overview of usage and available options, run:

    $ deface -h

The output may vary depending on your installed version, but it should look similar to this:

```
usage: deface [--output O] [--thresh T] [--scale WxH] [--preview] [--boxes]
              [--draw-scores] [--disable-progress-output] [--mask-scale M]
              [--replacewith {blur,solid,none,img,mosaic}]
              [--replaceimg REPLACEIMG] [--mosaicsize width] [--keep-audio]
              [--ffmpeg-config FFMPEG_CONFIG] [--backend {auto,onnxrt,opencv}]
              [--execution-provider EP] [--version] [--keep-metadata]
              [--tracking {on,off}] [--tracker {botsort,simple}]
              [--tracking-cmc {sparseOptFlow,orb,sift,ecc,none}]
              [--tracking-frames N] [--tracking-iou IOU] [--help]
              [input ...]

Video anonymization by face detection

positional arguments:
  input                 File path(s) or camera device name. It is possible to
                        pass multiple paths by separating them by spaces or by
                        using shell expansion (e.g. `$ deface vids/*.mp4`).
                        Alternatively, you can pass a directory as an input,
                        in which case all files in the directory will be used
                        as inputs. If a camera is installed, a live webcam
                        demo can be started by running `$ deface cam` (which
                        is a shortcut for `$ deface -p '<video0>'`.

options:
  --output, -o O        Output file name. Defaults to input path + postfix
                        "_anonymized".
  --thresh, -t T        Detection threshold (tune this to trade off between
                        false positive and false negative rate). Default: 0.2.
  --scale, -s WxH       Downscale images for network inference to this size
                        (format: WxH, example: --scale 640x360).
  --preview, -p         Enable live preview GUI (can decrease performance).
  --boxes               Use boxes instead of ellipse masks.
  --draw-scores         Draw detection scores onto outputs.
  --disable-progress-output
                        Disable video progress output to console.
  --mask-scale M        Scale factor for face masks, to make sure that masks
                        cover the complete face. Default: 1.3.
  --replacewith {blur,solid,none,img,mosaic}
                        Anonymization filter mode for face regions. "blur"
                        applies a strong gaussian blurring, "solid" draws a
                        solid black box, "none" does leaves the input
                        unchanged, "img" replaces the face with a custom image
                        and "mosaic" replaces the face with mosaic. Default:
                        "blur".
  --replaceimg REPLACEIMG
                        Anonymization image for face regions. Requires
                        --replacewith img option.
  --mosaicsize width    Setting the mosaic size. Requires --replacewith mosaic
                        option. Default: 20.
  --keep-audio, -k      Keep audio from video source file and copy it over to
                        the output (only applies to videos).
  --ffmpeg-config FFMPEG_CONFIG
                        FFMPEG config arguments for encoding output videos.
                        This argument is expected in JSON notation. For a list
                        of possible options, refer to the ffmpeg-imageio docs.
                        Default: '{"codec": "libx264"}'.
  --backend {auto,onnxrt,opencv}
                        Backend for ONNX model execution. Default: "auto"
                        (prefer onnxrt if available).
  --execution-provider, --ep EP
                        Override onnxrt execution provider (see
                        https://onnxruntime.ai/docs/execution-providers/). If
                        not specified, the presumably fastest available one
                        will be automatically selected. Only used if backend
                        is onnxrt.
  --version             Print version number and exit.
  --keep-metadata, -m   Keep metadata of the original image. Default : False.
  --tracking {on,off}   Track faces over video frames, so that faces that are
                        briefly missed by the detector are still anonymized.
                        Default: "on".
  --tracker {botsort,simple}
                        Face tracking algorithm. "botsort" uses BoT-SORT
                        (Kalman filter motion model, camera motion
                        compensation and optimal two-stage matching), "simple"
                        uses a lightweight tracker based on box overlap only.
                        Default: "botsort".
  --tracking-cmc {sparseOptFlow,orb,sift,ecc,none}
                        Camera motion compensation method of the "botsort"
                        tracker. "sparseOptFlow" is fast and robust, "orb" and
                        "sift" match image features, "ecc" is the most precise
                        but very slow, "none" disables it (for static
                        cameras). Default: "sparseOptFlow".
  --tracking-frames N   Maximum number of consecutive frames in which a
                        tracked face may be missed and still be anonymized (by
                        interpolating between detections, or by holding the
                        last known position). Output is delayed by N frames.
                        Default: 3.
  --tracking-iou IOU    Minimum overlap (intersection over union) between a
                        detection and the predicted position of a tracked face
                        to consider them the same face. Lower values allow
                        faster motion but increase the risk of confusing
                        faces. Default: 0.2 for "botsort", 0.3 for "simple".
  --help, -h            Show this help message and exit.
```

## Usage examples

In most use cases the default configuration should be sufficient, but depending on individual requirements and type of media to be processed, some of the options might need to be adjusted. In this section, some common example scenarios that require option changes are presented. All of the examples use the photo [examples/city.jpg](examples/city.jpg), but they work the same on any video or photo file.

### Drawing black boxes

By default, each detected face is anonymized by applying a blur filter to an ellipse region that covers the face. If you prefer to anonymize faces by drawing black boxes on top of them, you can achieve this through the `--boxes` and `--replacewith` options:

    $ deface examples/city.jpg --boxes --replacewith solid -o examples/city_anonymized_boxes.jpg

<img src="examples/city_anonymized_boxes.jpg" width="70%" alt="$ deface examples/city.jpg --enable-boxes --replacewith solid -o examples/city_anonymized_boxes.jpg"/>

### Mosaic anonymization

Another common anonymization option is to draw a mosaic pattern over faces. This is supported with the `--replacewith mosaic` option. The width of each of the quadratic mosaic fragments can be determined using the `--mosaicsize` option (default value: 20). Note that the mosaic size is measured in pixels, so you should consider increasing the size when processing higher-resolution inputs.

Usage example:

    $ deface examples/city.jpg --replacewith mosaic --mosaicsize 20 -o examples/city_anonymized_mosaic.jpg

<img src="examples/city_anonymized_mosaic.jpg" width="70%" alt="$ deface examples/city.jpg --replacewith mosaic --mosaicsize 20 -o examples/city_anonymized_mosaic.jpg"/>



### Tuning detection thresholds

The detection threshold (`--thresh`, `-t`) is used to define how confident the detector needs to be for classifying some region as a face. By default this is set to the value 0.2, which was found to work well on many test videos.

If you are experiencing too many false positives (i.e. anonymization filters applied at non-face regions) on your own video data, consider increasing the threshold.
On the other hand, if there are too many false negative errors (visible faces that are not anonymized), lowering the threshold is advisable.

The optimal value can depend on many factors such as video quality, lighting conditions and prevalence of partial occlusions. To optimize this value, you can set threshold to a very low value and then draw detection score overlays, as described in the [section below](#drawing-detection-score-overlays).

To demonstrate the effects of a threshold that is set too low or too high, see the examples outputs below:

`--thresh 0.02` (notice the false positives, e.g. at hand regions) | `--thresh 0.7` (notice the false negatives, especially at partially occluded faces)
:--:|:--:
![examples/city_anonymized_thresh0.02.jpg](examples/city_anonymized_thresh0.02.jpg) | ![$ deface examples/city_anonymized_thresh0.7.jpg](examples/city_anonymized_thresh0.7.jpg)


### Drawing detection score overlays

If you are interested in seeing the faceness score (a score between 0 and 1 that roughly corresponds to the detector's confidence that something *is* a face) of each detected face in the input, you can enable the `--draw-scores` option to draw the score of each detection directly above its location.

    $ deface examples/city.jpg --draw-scores -o examples/city_anonymized_scores.jpg

<img src="examples/city_anonymized_scores.jpg" width="70%" alt="$ deface examples/city.jpg --draw-scores -o examples/city_anonymized_scores.jpg"/>

This option can be useful to figure out an optimal value for the detection threshold that can then be set through the `--thresh` option.


### High-resolution media and performance issues

Since `deface` tries to detect faces in the unscaled full-res version of input files by default, this can lead to performance issues on high-res inputs (>> 720p). In extreme cases, even detection accuracy can suffer because the detector neural network has not been trained on ultra-high-res images.

To counter these performance issues, `deface` supports downsampling its inputs on-the-fly before detecting faces, and subsequently rescaling detection results to the original resolution. Downsampling only applies to the detection process, whereas the final output resolution remains the same as the input resolution.

This feature is controlled through the `--scale` option, which expects a value of the form `WxH`, where `W` and `H` are the desired width and height of downscaled input representations.
It is very important to make sure the aspect ratio of the inputs remains intact when using this option, because otherwise, distorted images are fed into the detector, resulting in decreased accuracy.

For example, if your inputs have the common aspect ratio 16:9, you can instruct the detector to run in 360p resolution by specifying `--scale 640x360`.
If the results at this fairly low resolution are not good enough, detection at 720p input resolution (`--scale 1280x720`) may work better.


### Face tracking in videos

The face detector looks at each video frame on its own. Because of motion blur, a head turn, partial occlusion or lighting changes, it can miss a face for a single frame or a few frames, which would leave that face briefly visible in the output.
To prevent this, `deface` tracks faces over video frames. Tracking is **enabled by default** for video files and camera inputs. Photos are not affected.

Two trackers are available (`--tracker`):

- **`botsort` (default)** is based on [BoT-SORT](https://github.com/NirAharon/BoT-SORT) (Aharon et al., *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, 2022), a state-of-the-art multi-object tracker that is also used by the tracking mode of Ultralytics YOLO. Its tracker code is ported into `deface` (MIT license, see [`deface/botsort`](deface/botsort)), without its person re-identification network.
- **`simple`** is a lightweight tracker based on box overlap only. It works well for static or smoothly moving cameras, but loses faces when the camera shakes.

#### How tracking works

1. **Following faces over frames (BoT-SORT).** Every face gets a *track* with a Kalman filter that estimates its position, size and velocity, and predicts where the face will be in the next frame. Before matching, these predictions are corrected for camera motion: the motion of the whole image between two frames (pans, shakes, zoom) is estimated with sparse optical flow (`--tracking-cmc`). Detections are then assigned to the predicted tracks with optimal (Hungarian) matching on box overlap (`--tracking-iou`), so that two different people are not treated as the same face, even when they cross each other. A face that is lost is kept for about one second and gets its track back when it is found again.
2. **Using weak detections for known faces.** With tracking enabled, the detector runs at half of the `--thresh` value. Detections with a score between half of `--thresh` and `--thresh` are only used if they continue an existing track (in a second matching step, as in ByteTrack and BoT-SORT), which catches faces whose score drops briefly (e.g. during a head turn). New faces still need a score above `--thresh`, so this does not add false positives in other parts of the image.
3. **Only trusting reliable tracks.** False positives (e.g. a bag or a pattern that looks a bit like a face) are typically detected confidently in a few frames only. A track is therefore only trusted if its face was detected with a score above `--thresh` in at least 2 frames, and in at least half of the frames the track spans. Weak detections and filled-in boxes (see below) are only used for trusted tracks. Detections with a score above `--thresh` are always anonymized, exactly as without tracking.
4. **Filling gaps.** The output is written with a delay of `--tracking-frames` frames, so `deface` can look ahead before anonymizing a frame:
   - If a face is detected in frame 1, missed in frame 2 and detected again in frame 3, its box in frame 2 is interpolated between the boxes of frames 1 and 3. With `botsort`, both boxes are first moved to frame 2 according to the estimated camera motion, so the box stays on the face when the camera moves. This works for gaps of up to `--tracking-frames` consecutive frames.
   - If a face is not detected again (e.g. because the person left the picture or the detector lost them), it stays masked for a few frames: as many frames as the face was confidently detected, but at most `--tracking-frames`. With `botsort`, the mask follows the face's predicted motion and the camera motion during that time.
   - If a filled-in box overlaps a face that was actually detected in the same frame, only the detected box is used, so faces are not masked twice.
5. **Backward tracking.** When a new face is found, `deface` also looks back at the frames that are still in the look-ahead buffer. Weak detections of that face in earlier frames, which were not used yet because no track existed, are linked to the new track. In addition, its first box is masked backward over the frames before it was first detected (as many frames as it is confidently detected, at most `--tracking-frames`), following the camera motion. This covers faces at the very beginning of a video and faces that enter the picture, which the detector often only finds after a few frames.

#### Options

Option | Default | Description
:--|:--|:--
`--tracking {on,off}` | `on` | Enable or disable face tracking for videos. With `off`, every frame is processed independently, as in earlier versions of `deface`.
`--tracker {botsort,simple}` | `botsort` | Tracking algorithm (see above).
`--tracking-frames N` | `3` | Maximum number of consecutive frames in which a face may be missed and still be masked, by interpolation or by holding its first or last known position. This is also the output delay in frames, and the number of earlier frames that backward tracking can reach. `0` disables gap filling and backward tracking, but weak detections are still used for known faces.
`--tracking-iou IOU` | `0.2` (`botsort`), `0.3` (`simple`) | Minimum overlap between a detection and the predicted position of a track to consider them the same face. Lower values allow faster motion, higher values make confusing two nearby faces less likely.
`--tracking-cmc {sparseOptFlow,orb,sift,ecc,none}` | `sparseOptFlow` | Camera motion compensation of the `botsort` tracker. `sparseOptFlow` is fast and robust. `sift` is about as accurate but 3x slower, `ecc` is slightly more accurate but very slow (about 0.8 s per frame), and `orb` is less reliable. Use `none` for videos from a static camera to save a little time.

#### Examples

Use tracking with the default settings:

    $ deface myvideos/vid1.mp4

Bridge longer detection gaps, for example in shaky or low-quality footage:

    $ deface myvideos/vid1.mp4 --tracking-frames 8

Allow faster face motion between frames (e.g. low frame rate videos):

    $ deface myvideos/vid1.mp4 --tracking-iou 0.1

Video from a static camera (e.g. a surveillance camera), without camera motion compensation:

    $ deface myvideos/vid1.mp4 --tracking-cmc none

Use the simple tracker, or disable tracking and process every frame independently:

    $ deface myvideos/vid1.mp4 --tracker simple
    $ deface myvideos/vid1.mp4 --tracking off

#### Comparison

The following numbers were measured on two synthetic 40-frame videos made from [examples/city.jpg](examples/city.jpg) (about 22 faces per frame, every 5th frame motion-blurred): one with a smooth camera pan and one with a shaky handheld camera (random shifts of up to 25 pixels per frame). *Missed faces* counts faces that are not masked in a frame, *false masks* counts masks that do not cover a face (most of these are false detections that also occur without tracking).

Mode | Pan: missed faces | Pan: false masks | Shaky: missed faces | Shaky: false masks
:--|--:|--:|--:|--:
`--tracking off` | 19.6% | 35 | 18.7% | 21
`--tracker simple` | 6.9% | 74 | 17.5% | 247
`--tracker botsort` (default) | 6.6% | 60 | 4.0% | 23

Tracking adds roughly 15 ms per frame (at 640x480 pixels) with the default settings, which is small compared with face detection.

#### Trade-offs and limitations

- **Output delay:** Frames are written `--tracking-frames` frames late. For files this makes no difference. In the live camera preview (`deface cam`) it causes a small delay of about 0.1 seconds at 30 fps with the default setting.
- **Masks can linger:** When a face disappears, its mask can stay in place for up to `--tracking-frames` frames (and appear up to `--tracking-frames` frames before a face is first detected). Larger values bridge longer gaps but also leave masks longer on places where a face no longer (or not yet) is.
- **More masked regions:** Because weak detections and filled-in boxes are used for reliably tracked faces, slightly more regions are masked than without tracking. If the detector repeatedly finds the same non-face object, tracking treats it like a face and fills its gaps as well. Use `--tracking off` if you need the exact per-frame behaviour.
- **Unreliable faces are not filled in:** A face that is confidently detected in fewer than half of the frames (e.g. very small or mostly hidden faces) is treated like a possible false positive: its confident detections are masked, but gaps between them are not filled. Lowering `--thresh` can help in that case.
- **Gaps that are too long:** A face missed for more than `--tracking-frames` consecutive frames is not filled in. Increase `--tracking-frames` or lower `--thresh` in that case.
- **Short buffers and new faces:** Backward tracking only reaches frames that are still in the look-ahead buffer, and only once the new face is trusted. With a small `--tracking-frames` value, the first frames of a new face may therefore not be masked. Larger values (e.g. `--tracking-frames 10`) work better for this.
- **No appearance model:** BoT-SORT can optionally recognize people by their appearance with a person re-identification network. This is not included, because that network is trained on whole bodies rather than faces and would require PyTorch. Faces are therefore followed by their motion only.


## Hardware acceleration

Depending on your available hardware, you can speed up neural network inference by enabling the optional [ONNX Runtime](https://microsoft.github.io/onnxruntime/) backend of `deface`. For optimal performance you should install it with appropriate [Execution Providers](https://onnxruntime.ai/docs/execution-providers) for your system. If you have multiple Execution Providers installed, ONNX Runtime will try to automatically use the fastest one available.

Here are some recommendations for common setups:

### CUDA (only for Nvidia GPUs)

If you have a CUDA-capable GPU, you can enable GPU acceleration by installing the relevant packages:

    $ python3 -m pip install onnx onnxruntime-gpu

If the `onnxruntime-gpu` package is found and a GPU is available, the face detection network is automatically offloaded to the GPU.
This can significantly improve the overall processing speed.

### DirectML (only for Windows)

Windows users with capable non-Nvidia GPUs can enable GPU-accelerated inference with DirectML by installing:

    $ python3 -m pip install onnx onnxruntime-directml

### OpenVINO

OpenVINO can accelerate inference even on CPU-only systems by a few percent, compared to the default OpenCV and ONNX Runtime implementations. It works on Linux and Windows, but not yet on Python 3.11 as of July 2023. Install the backend with:

    $ python3 -m pip install onnx onnxruntime-openvino


### Other platforms

If you your setup doesn't fit with these recommendations, look into the available options at the [Execution Provider](https://onnxruntime.ai/docs/execution-providers/#summary-of-supported-execution-providers) documentation and find the respective installation instructions in the [ONNX Runtime build matrix](https://microsoft.github.io/onnxruntime/).


## How it works

The included face detection system is based on CenterFace ([code](https://github.com/Star-Clouds/centerface), [paper](https://arxiv.org/abs/1911.03599)), a deep neural network optimized for fast but reliable detection of human faces in photos.
The network was trained on the [WIDER FACE](http://shuoyang1213.me/WIDERFACE/) dataset, which contains annotated photos showing faces in a wide variety of scales, poses and occlusions.

Although the face detector is originally intended to be used for normal 2D images, `deface` can also use it to detect faces in video data by analyzing each video frame and linking the detections over frames with the BoT-SORT multi-object tracker (see [Face tracking in videos](#face-tracking-in-videos)).
The face bounding boxes predicted by the CenterFace detector are then used as masks to determine where to apply anonymization filters.


## Credits

- The face tracker is based on [BoT-SORT](https://github.com/NirAharon/BoT-SORT) by Nir Aharon, Roy Orfaig and Ben-Zion Bobrovsky (MIT license), whose tracker code is included in [`deface/botsort`](deface/botsort) with modifications.
- `centerface.py` is based on https://github.com/Star-Clouds/centerface (revision [8c39a49](https://github.com/Star-Clouds/CenterFace/tree/8c39a497afb78fb2c064eb84bf010c273bb7d3ce)),
  [released under MIT license](https://github.com/Star-Clouds/CenterFace/blob/36afed/LICENSE)
- The included model file `centerface.onnx` is an unmodified copy of the [`centerface_bnmerged.onnx`](https://github.com/Star-Clouds/CenterFace/blob/b82ec0c4844e89fd5a0305986aed9bdf33c72585/models/onnx/centerface_bnmerged.onnx) from https://github.com/Star-Clouds/centerface
- The original source of the example images in the `examples` directory can be found [here](https://www.pexels.com/de-de/foto/stadt-kreuzung-strasse-menschen-109919/) (released under the [Pexels photo license](https://www.pexels.com/photo-license/))
