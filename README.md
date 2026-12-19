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
usage: deface.py [--output O] [--thresh T] [--scale WxH] [--preview] [--boxes]
                 [--draw-scores] [--disable-progress-output] [--mask-scale M]
                 [--replacewith {blur,solid,none,img,mosaic}]
                 [--replaceimg REPLACEIMG] [--mosaicsize width] [--keep-audio]
                 [--ffmpeg-config FFMPEG_CONFIG]
                 [--backend {auto,onnxrt,opencv}] [--execution-provider EP]
                 [--version] [--keep-metadata]
                 [--projection {auto,flat,equirect}] [--tracking {on,off}]
                 [--tracker {botsort,simple}]
                 [--tracking-cmc {sparseOptFlow,orb,sift,ecc,none}]
                 [--tracking-frames N] [--tracking-hold SECONDS]
                 [--tracking-min-detections K] [--tracking-color DIFF]
                 [--tracking-color-hold SECONDS] [--tracking-bodies {on,off}]
                 [--body-model MODEL] [--tracking-body-hold SECONDS]
                 [--tracking-smooth FRAMES] [--tracking-iou IOU] [--help]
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
  --projection {auto,flat,equirect}
                        Projection of the input. "equirect" is for 360 degree
                        videos and photos in equirectangular projection: faces
                        are detected in undistorted perspective views,
                        tracking follows the camera rotation, and masks wrap
                        around the left and right edge. "auto" treats inputs
                        with an aspect ratio of exactly 2:1 as
                        equirectangular. Default: "auto".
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
  --tracking-frames N   Look-ahead buffer of the face tracking: maximum number
                        of consecutive frames in which a tracked face may be
                        missed and still be anonymized by interpolating
                        between its detections, and how far backward tracking
                        reaches. Output is delayed by N frames, and N frames
                        are kept in memory. Default: 60.
  --tracking-hold SECONDS
                        How long a tracked face that is lost (and not found
                        again) is still anonymized, following its predicted
                        motion. Also limits how long a face is anonymized
                        before it is first detected (except for faces found in
                        the first 2 x SECONDS of the video, which are
                        anonymized from the first frame on). Default: 0.5.
  --tracking-min-detections K
                        Faces that are detected in fewer than K frames
                        (counting the look-ahead buffer) are not anonymized:
                        these are mostly false positives. Use 1 to anonymize
                        every detection above the threshold, as without
                        tracking. Default: 3.
  --tracking-color DIFF
                        Colour check: when a tracked face is not detected in a
                        frame, compare the colours where it was in the
                        previous frame with the same place in this frame
                        (following the camera motion). If the mean colour
                        difference (0-1) is at most DIFF, the face is
                        considered still there and stays anonymized. 0
                        disables the colour check. Only with "--tracker
                        botsort". Default: 0.08.
  --tracking-color-hold SECONDS
                        Maximum time the colour check keeps a face that is no
                        longer detected. Default: 2.
  --tracking-bodies {on,off}
                        Experimental: also detect and track persons (bodies),
                        link each face to the body it belongs to, and keep
                        anonymizing the face at its place on the body when the
                        face detector loses it (e.g. when the person turns
                        away). Downloads a person detection model on first use
                        (see --body-model) and roughly doubles the processing
                        time. Only with "--tracker botsort". Default: "off".
  --body-model MODEL    Person detection model for "--tracking-bodies": "nano"
                        (4 MB, fastest), "tiny" (20 MB) or "s" (36 MB, most
                        accurate), YOLOX models downloaded on first use, or
                        the path of a YOLOX ONNX file. Default: "tiny".
  --tracking-body-hold SECONDS
                        With "--tracking-bodies": how long (at most) a face is
                        placed on its body before or after it was detected.
                        Default: 5.
  --tracking-smooth FRAMES
                        Smooth the position and size of the masks of tracked
                        faces over FRAMES frames before and after (following
                        the camera motion), so that their shape changes
                        gradually instead of jittering from frame to frame.
                        The mask still covers the detected face. 0 disables
                        smoothing. Only with "--tracker botsort". Default: 3.
  --tracking-iou IOU    Minimum overlap (intersection over union) between a
                        detection and the predicted position of a tracked face
                        to consider them the same face. Lower values allow
                        faster motion but increase the risk of confusing
                        faces. Default: 0.2 for "botsort", 0.3 for "simple".
  --help, -h            Show this help message and exit.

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

- **`botsort` (default)** is based on [BoT-SORT](https://github.com/NirAharon/BoT-SORT) (Aharon et al., *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, 2022), a state-of-the-art multi-object tracker that is also used by the tracking mode of Ultralytics YOLO. Its tracker code is ported into `deface` (MIT license, see [`deface/botsort`](deface/botsort)), without its person re-identification network. It supports 360 degree video (see [360 degree videos and photos](#360-degree-videos-and-photos)).
- **`simple`** is a lightweight tracker based on box overlap only. It works well for static or smoothly moving cameras, but loses faces when the camera shakes, and it does not support 360 degree video.

#### Recommended settings

On real 360 degree footage from a walking, handheld camera, these settings anonymized all faces during the entire video, at the correct place:

    $ deface myvideo.mov --tracking-smooth 0 --tracking-cmc ecc --tracking-bodies off

- `--tracking-smooth 0` draws every mask exactly at the detected face, without averaging it over neighbouring frames.
- `--tracking-cmc ecc` uses the most accurate (but slowest, about 0.8 s per 640x480 frame) camera motion estimation for normal videos. For 360 degree videos, every value other than `none` uses the 3D camera rotation estimate (see below), so there it gives the same result as the default.
- `--tracking-bodies off` (the default) leaves out the experimental body tracking.

The full command used for that footage, with a mosaic filter and larger masks:

    $ deface clip.mov --replacewith mosaic --mask-scale 1.6 --tracking-smooth 0 --tracking-cmc ecc --tracking-bodies off

#### How tracking works

1. **Following faces over frames (BoT-SORT).** Every face gets a *track* with a Kalman filter that estimates its position, size and velocity, and predicts where the face will be in the next frame. Before matching, these predictions are corrected for camera motion: the motion of the whole image between two frames (pans, shakes, zoom) is estimated with sparse optical flow (`--tracking-cmc`); for 360 degree video, it is estimated as a 3D camera rotation. Detections are then assigned to the predicted tracks with optimal (Hungarian) matching on box overlap (`--tracking-iou`), so that two different people are not treated as the same face, even when they cross each other. A face that is lost keeps its track for at least one second and at least `--tracking-frames` frames, and gets it back when it is found again. BoT-SORT drops a new track that is not detected again in the very next frame; such a face is re-linked when it is detected again at the same place (overlap of at least 30%), so that faces that are only detected every few frames are tracked too.
2. **Using weak detections for known faces.** With tracking enabled, the detector runs at half of the `--thresh` value. Detections with a score between half of `--thresh` and `--thresh` are only used if they continue an existing track (in a second matching step, as in ByteTrack and BoT-SORT), which catches faces whose score drops briefly (e.g. during a head turn). New faces still need a score above `--thresh`, so this does not add false positives in other parts of the image.
3. **Dropping false positives.** False positives (e.g. a bag or a pattern that looks a bit like a face) are typically detected in a single frame or in a few frames only. Faces that are detected in fewer than `--tracking-min-detections` frames (default: 3, counting the frames in the look-ahead buffer) are not masked at all. Beyond that, a track is only trusted if its face was detected with a score above `--thresh` in at least 2 frames, and in at least 25% (`botsort`) or 50% (`simple`) of the frames the track spans. Weak detections and estimated boxes (see below) are only used for trusted tracks; detections with a score above `--thresh` are used for every face that passes `--tracking-min-detections`.
4. **Filling gaps (look-ahead buffer).** The output is written with a delay of `--tracking-frames` frames (default: 60), so `deface` can look ahead before anonymizing a frame. If a face is detected in frame 1, missed in frames 2 to 4 and detected again in frame 5, its boxes in frames 2 to 4 are interpolated between the boxes of frames 1 and 5. With `botsort`, both boxes are first moved to the missing frame according to the estimated camera motion, so the box stays on the face when the camera moves. This works for gaps of up to `--tracking-frames` consecutive frames.
5. **Following lost faces.** If a face is not detected again (e.g. because the person left the picture or turned away), it stays masked for up to `--tracking-hold` seconds (default: 0.5), but for at most as many frames as the face was confidently detected. With `botsort`, the mask follows the face's predicted motion (Kalman filter) and the camera motion during that time. This does not depend on the look-ahead buffer.
6. **Colour check (`botsort`).** When a tracked face is not detected in a frame (e.g. because it is turned away, blurred or partly hidden), `deface` compares the colours where the face was in the previous frame with the colours at the same place in the current frame, after moving that place with the camera motion. It also checks the position predicted by the face's motion. If the colours are nearly the same (mean colour difference of at most `--tracking-color`, default 0.08 on a scale of 0 to 1), the face is considered still there and stays masked at that position. This is repeated frame by frame, each time comparing with the previous frame, for up to `--tracking-color-hold` seconds (default: 2) after the face was last detected. When the person walks away, the colours at that place change and the check stops. On test videos, faces in the same place differed by about 0.03 between frames, and the image next to a face by more than 0.13.
7. **Backward tracking.** When a new face is found, `deface` also looks back at the frames that are still in the look-ahead buffer. Weak detections of that face in earlier frames, which were not used yet because no track existed, are linked to the new track. In addition, its first box is masked backward over the frames before it was first detected (as long as for lost faces, see above), following the camera motion. This covers faces that enter the picture, which the detector often only finds after a few frames. Faces that are first found within the first 2 x `--tracking-hold` seconds of the video are masked backward all the way to the first frame, since they were most likely there from the start.
8. **Smoothing (`botsort`).** The detector's boxes jump a little in position and size from frame to frame, even for a still face. Each detected box is therefore averaged with the boxes of the same face in up to `--tracking-smooth` frames before and after (default: 3; weighted by distance in time, and moved to the current frame with the camera motion first), so the mask changes shape gradually. Frames before and after are used in pairs, so faces that move or grow steadily are not lagged behind. For privacy, the smoothed box always covers the detected box (except for at most 5% of its size on each side).
9. **Safety margin.** Estimated boxes (interpolated, predicted or held, not detected) are enlarged by 10% of their size per frame of distance to the nearest detection of the face, up to 50%. A slightly larger mask is better than a mask next to a fast moving or turning face.
10. **No double masks.** If an estimated box overlaps a face that was actually detected in the same frame, only the detected box is used.

#### Options

Option | Default | Description
:--|:--|:--
`--tracking {on,off}` | `on` | Enable or disable face tracking for videos. With `off`, every frame is processed independently, as in earlier versions of `deface`.
`--tracker {botsort,simple}` | `botsort` | Tracking algorithm (see above).
`--tracking-frames N` | `60` | Size of the look-ahead buffer: maximum number of consecutive frames in which a face may be missed and still be masked by interpolation, and how far backward tracking reaches. This is also the output delay in frames, and the number of frames kept in memory (see the limitations below). `0` disables gap filling and backward tracking.
`--tracking-hold SECONDS` | `0.5` | How long a lost face (that is not found again) is still masked, following its predicted motion. Also limits how long a face is masked before it is first detected (except at the start of the video, see above).
`--tracking-min-detections K` | `3` | Faces detected in fewer than K frames are not masked (false positive filter). `1` masks every detection above `--thresh`, as without tracking. Needs a look-ahead buffer (`--tracking-frames` > 0) to see later detections of a face.
`--tracking-color DIFF` | `0.08` | Colour check: maximum mean colour difference (0 to 1) for a face that is not detected to be considered still in place. Higher values keep faces more often, but may also keep masks on places a face has left (e.g. a uniform wall). `0` disables the colour check. `botsort` only.
`--tracking-color-hold SECONDS` | `2` | Maximum time the colour check keeps a face that is no longer detected.
`--tracking-smooth FRAMES` | `3` | Smooth the mask position and size over FRAMES frames before and after. `0` disables smoothing. `botsort` only.
`--tracking-iou IOU` | `0.2` (`botsort`), `0.3` (`simple`) | Minimum overlap between a detection and the predicted position of a track to consider them the same face. Lower values allow faster motion, higher values make confusing two nearby faces less likely.
`--tracking-cmc {sparseOptFlow,orb,sift,ecc,none}` | `sparseOptFlow` | Camera motion compensation of the `botsort` tracker. `sparseOptFlow` is fast and robust. `sift` is about as accurate but 3x slower, `ecc` is slightly more accurate but very slow (about 0.8 s per frame), and `orb` is less reliable. Use `none` for videos from a static camera to save a little time. For 360 degree video, any value other than `none` uses the 3D camera rotation estimate.

#### Examples

Use tracking with the default settings:

    $ deface myvideos/vid1.mp4

Bridge even longer detection gaps, and keep masks on lost faces for one second:

    $ deface myvideos/vid1.mp4 --tracking-frames 120 --tracking-hold 1

Use less memory for high resolution videos (shorter look-ahead buffer):

    $ deface myvideos/vid1.mp4 --tracking-frames 15

Allow faster face motion between frames (e.g. low frame rate videos):

    $ deface myvideos/vid1.mp4 --tracking-iou 0.1

Video from a static camera (e.g. a surveillance camera), without camera motion compensation:

    $ deface myvideos/vid1.mp4 --tracking-cmc none

Mask every confident detection, even faces detected in a single frame, and draw the raw (unsmoothed) detector boxes:

    $ deface myvideos/vid1.mp4 --tracking-min-detections 1 --tracking-smooth 0

Keep masks on faces that stay in place but are not detected for longer (up to 5 seconds), or disable the colour check:

    $ deface myvideos/vid1.mp4 --tracking-color-hold 5
    $ deface myvideos/vid1.mp4 --tracking-color 0

Use the simple tracker, or disable tracking and process every frame independently:

    $ deface myvideos/vid1.mp4 --tracker simple
    $ deface myvideos/vid1.mp4 --tracking off

#### Comparison

The following numbers were measured with the default settings on synthetic 40-frame videos made from [examples/city.jpg](examples/city.jpg), with every 5th frame motion-blurred: a smooth camera pan and a shaky handheld camera (random shifts of up to 25 pixels per frame), both 640x480 with about 22 faces per frame. *Missed faces* counts faces that are not masked in a frame, *false masks* counts masks that do not cover a face (most of these are false detections that also occur without tracking).

Mode | Pan: missed faces | Pan: false masks | Shaky: missed faces | Shaky: false masks
:--|--:|--:|--:|--:
`--tracking off` | 19.6% | 35 | 18.7% | 21
`--tracker simple` | 9.1% | 74 | 18.7% | 21
`--tracker botsort` (default) | 3.7% | 61 | 0.5% | 28

Tracking adds roughly 15 ms per frame (at 640x480 pixels) with the default settings, which is small compared with face detection. For results on 360 degree video, see the next section.

#### Body tracking (experimental)

With `--tracking-bodies on`, `deface` also detects persons (bodies) with a [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) person detector and tracks them with a second BoT-SORT tracker (reusing the camera motion estimate of the face tracker). Bodies are large and stay visible when a face is turned away, blurred, partly hidden or too small for the face detector. The body tracking works like this:

1. **Linking faces to bodies.** In every frame, detected faces are matched one-to-one (Hungarian matching) to the bodies whose head area they are in: near the top center of the body box, with a plausible size. A face is linked to a body once it was found in the head area of that body in at least 3 frames, and in at least half of the frames where it was in the head area of any body. A face linked to a body is trusted as a real face sooner (the 25% detection ratio of the reliability check is not needed).
2. **Following the body.** In a frame where a linked face is not detected (and no colour match was found), its box from the nearest frames where both were detected is moved along with the body: shifted with the top center of the body box, and scaled with the body size (by at most 25%). The result gets a 50% safety margin, as body boxes jitter more than face boxes. This works for up to `--tracking-body-hold` seconds (default: 5) before or after the face was detected, also beyond the look-ahead buffer for faces that are lost, and backward for faces that are first detected later.
3. **Long gaps.** In a gap between two detections, the face is interpolated near the detections (up to 3 frames away), and placed on its body further away: over long gaps, small errors of the camera motion estimate add up, while the body is found in every frame.
4. **Finding faces again.** When a face is detected again in the head area of the body it belongs to, it continues its earlier track. A body track that breaks (e.g. when the person is hidden for a few frames) continues its earlier track as well when it starts at the same place, and is predicted for up to 5 frames while lost.

Option | Default | Description
:--|:--|:--
`--tracking-bodies {on,off}` | `off` | Enable body tracking (`botsort` only).
`--body-model MODEL` | `tiny` | Person detection model: `nano` (4 MB), `tiny` (20 MB) or `s` (36 MB), downloaded on first use to `~/.cache/deface` (or the folder in the `DEFACE_CACHE` environment variable), or the path of a YOLOX ONNX file. Larger models find more (and smaller) persons, but are slower.
`--tracking-body-hold SECONDS` | `5` | How long a face is placed on its body before or after it was detected.

Example:

    $ deface myvideos/vid1.mp4 --tracking-bodies on

Measured on a synthetic 90-frame 360 degree video (5.7K, 75 faces per frame in a dense crowd) in which 30% of the faces were removed from the face detections for 1.5 seconds, as if those persons turned away:

Mode | Missed faces (all) | False masks | Turned-away faces missed
:--|--:|--:|--:
default (no bodies) | 13.4% | 361 | 48.0%
`--tracking-bodies on` | 12.7% | 393 | 43.1%

Without turned-away faces, the results with and without bodies were the same within 0.1%. In this test, only 30% of the turned-away faces could be linked to a body: in a dense crowd, most persons in the back are hidden behind others, so their bodies are not detected. For the faces that were linked to a body, missed faces dropped from 42% to 24%. Body detection took 0.45 s per frame with the `tiny` model (12 perspective views), in addition to 1.3 s for face detection. On flat videos, it takes about 30 ms per frame.

Limitations of this prototype: in dense crowds, a face can be linked to the wrong body, or not at all; faces of persons whose body is not visible (close-ups, crowds) are not helped; and on a test video with a camera pan, 0.7% more faces were missed with bodies than without (32 vs. 38 of 854).

#### Trade-offs and limitations

- **Output delay and memory:** Frames are written `--tracking-frames` frames late, and that many frames are kept in memory: 60 frames of a 1080p video take about 0.4 GB, 60 frames of a 5.7K 360 degree video (5760x2880) about 3 GB. `deface` prints a note when the buffer needs more than 2 GB; use a smaller `--tracking-frames` value if you run out of memory. In the live camera preview (`deface cam`), the delay is noticeable (2 seconds at 30 fps with the default setting).
- **Masks can linger:** When a face disappears, its mask can stay in place for up to `--tracking-hold` seconds (and appear up to that long before a face is first detected). Larger values cover faces that are lost for longer, but also leave masks longer on places where a face no longer (or not yet) is.
- **More masked regions:** Because weak detections and estimated boxes are used for reliably tracked faces, and estimated boxes get a safety margin, slightly more is masked than without tracking. If the detector repeatedly finds the same non-face object, tracking treats it like a face and fills its gaps as well. Use `--tracking off` if you need the exact per-frame behaviour.
- **Faces detected in only one or two frames are not masked:** With the default `--tracking-min-detections 3`, a real face that the detector finds in fewer than 3 frames (counting weak detections in the frames around it) stays unmasked in those frames. Use `--tracking-min-detections 1` if every detection must be masked.
- **Unreliable faces are not filled in:** A face that is confidently detected in fewer than 25% (`botsort`) or 50% (`simple`) of the frames (e.g. very small or mostly hidden faces) is treated like a possible false positive: its confident detections are masked (if it passes `--tracking-min-detections`), but gaps between them are not filled. Lowering `--thresh` can help in that case.
- **Colour check on plain backgrounds:** If a face disappears in front of a background of the same colour (e.g. a person with a skin-coloured jacket turning around, or a face leaving a plain wall of similar colour), the colour check can keep the mask in place for up to `--tracking-color-hold` seconds. Lower `--tracking-color-hold` or `--tracking-color` if masks stay too long.
- **Gaps that are too long:** A face missed for more than `--tracking-frames` consecutive frames is not interpolated; it is only masked for `--tracking-hold` seconds after it was lost and before it is found again.
- **No appearance model:** BoT-SORT can optionally recognize people by their appearance with a person re-identification network. This is not included, because it would require PyTorch. Faces (and bodies, with `--tracking-bodies`) are therefore followed by their motion, and the colour check (see above).

### 360 degree videos and photos

`deface` supports 360 degree videos and photos in equirectangular projection (the common format of 360 degree cameras, with an aspect ratio of 2:1). Inputs with an aspect ratio of 2:1 (within 1%) are treated as equirectangular automatically (`--projection auto`); use `--projection equirect` or `--projection flat` to set it explicitly.

Some 360 degree videos are exported in a standard video size with black bars, e.g. a 1920x960 picture in a 1920x1080 frame. If the first frame has black bars (top and bottom, or left and right) around a 2:1 picture, `deface` processes only that picture as a 360 degree picture, so that faces crossing the left and right edge are handled correctly, and keeps the bars unchanged. (Before, such videos were treated as normal videos: masks were cut off at the edge, and faces lost their track when crossing it.) On a synthetic letterboxed 360 degree video (1920x960 picture in 1920x1080) with faces crossing the edge, this reduced faces left unmasked near the edge from 67% to 16%. Use `--projection flat` to process such a video as a normal video.

Equirectangular frames need special handling:

- **Distortion:** away from the horizon, faces are stretched horizontally (twice as wide at 60 degrees up or down), which the face detector was not trained for. `deface` therefore detects faces in 16 overlapping undistorted perspective views of the sphere (8 around the horizon, 4 looking up and 4 looking down, with a field of view of 90 degrees each) at the full resolution of the frame, and maps the detected boxes back to the equirectangular frame. This makes face detection about 3 times slower than on the plain frame. `--scale` is not used for the perspective views.
- **The seam:** the left and right edges of the frame are neighbours. Faces on the edge are detected as a whole, masks that cross the edge are continued on the other side, and faces that cross the edge keep their track.
- **Camera motion:** when a 360 degree camera turns, the content of the frame does not simply shift; it moves differently in every part of the frame. The `botsort` tracker therefore estimates the camera motion between frames as a 3D rotation (from sparse optical flow, with outliers such as moving people ignored), and moves predicted and estimated boxes with that rotation on the sphere.

Example:

    $ deface my360video.mp4
    $ deface my360video.mp4 --projection equirect   # if the aspect ratio is not 2:1

Results on a synthetic 40-frame 360 degree video (2560x1280, the crowd photo placed three times around the sphere: on the seam, 45 degrees up and 20 degrees down, about 75 faces per frame, with a camera that keeps turning and shakes, and every 5th frame motion-blurred):

Mode | Missed faces | False masks
:--|--:|--:
`--tracking off --projection flat` | 28.9% | 52
`--tracking off` (360 degree detection) | 21.8% | 81
`--projection flat` (tracking without 360 degree support) | 21.1% | 2379
default (360 degree detection and tracking) | 1.4% | 122

Without 360 degree support, the tracker misinterprets the camera rotation, which leaves many masks next to the faces.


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
- The optional body tracking (`--tracking-bodies`) uses the [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) person detection models by Megvii (Apache-2.0 license), which are downloaded on first use and not included.
- `centerface.py` is based on https://github.com/Star-Clouds/centerface (revision [8c39a49](https://github.com/Star-Clouds/CenterFace/tree/8c39a497afb78fb2c064eb84bf010c273bb7d3ce)),
  [released under MIT license](https://github.com/Star-Clouds/CenterFace/blob/36afed/LICENSE)
- The included model file `centerface.onnx` is an unmodified copy of the [`centerface_bnmerged.onnx`](https://github.com/Star-Clouds/CenterFace/blob/b82ec0c4844e89fd5a0305986aed9bdf33c72585/models/onnx/centerface_bnmerged.onnx) from https://github.com/Star-Clouds/centerface
- The original source of the example images in the `examples` directory can be found [here](https://www.pexels.com/de-de/foto/stadt-kreuzung-strasse-menschen-109919/) (released under the [Pexels photo license](https://www.pexels.com/photo-license/))
