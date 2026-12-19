#!/usr/bin/env python3

import argparse
import itertools
import json
import mimetypes
import os
from collections import deque
from typing import Dict, Tuple

import tqdm
import skimage.draw
import numpy as np
import imageio
import imageio.v2 as iio
import imageio.plugins.ffmpeg
import cv2

from deface import __version__
from deface.centerface import CenterFace
from deface.tracking import FaceTracker
from deface.tracking_botsort import BotSortFaceTracker
from deface.equirect import EquirectDetector, draw_wrapped, find_equirect_area, is_equirect_shape


def scale_bb(x1, y1, x2, y2, mask_scale=1.0):
    s = mask_scale - 1.0
    h, w = y2 - y1, x2 - x1
    y1 -= h * s
    y2 += h * s
    x1 -= w * s
    x2 += w * s
    return np.round([x1, y1, x2, y2]).astype(int)


def draw_det(
        frame, score, det_idx, x1, y1, x2, y2,
        replacewith: str = 'blur',
        ellipse: bool = True,
        draw_scores: bool = False,
        ovcolor: Tuple[int] = (0, 0, 0),
        replaceimg = None,
        mosaicsize: int = 20
):
    if x2 - x1 < 2 or y2 - y1 < 2:
        # Empty (or nearly empty) after clipping to the frame, e.g. an estimated box
        # of a tracked face that has (almost) left the frame
        return
    if replacewith == 'solid':
        cv2.rectangle(frame, (x1, y1), (x2, y2), ovcolor, -1)
    elif replacewith == 'blur':
        bf = 2  # blur factor (number of pixels in each dimension that the face will be reduced to)
        blurred_box =  cv2.blur(
            frame[y1:y2, x1:x2],
            (abs(x2 - x1) // bf, abs(y2 - y1) // bf)
        )
        if ellipse:
            roibox = frame[y1:y2, x1:x2]
            # Get y and x coordinate lists of the "bounding ellipse"
            ey, ex = skimage.draw.ellipse((y2 - y1) // 2, (x2 - x1) // 2, (y2 - y1) // 2, (x2 - x1) // 2)
            roibox[ey, ex] = blurred_box[ey, ex]
            frame[y1:y2, x1:x2] = roibox
        else:
            frame[y1:y2, x1:x2] = blurred_box
    elif replacewith == 'img':
        target_size = (x2 - x1, y2 - y1)
        resized_replaceimg = cv2.resize(replaceimg, target_size)
        if replaceimg.shape[2] == 3:  # RGB
            frame[y1:y2, x1:x2] = resized_replaceimg
        elif replaceimg.shape[2] == 4:  # RGBA
            frame[y1:y2, x1:x2] = frame[y1:y2, x1:x2] * (1 - resized_replaceimg[:, :, 3:] / 255) + resized_replaceimg[:, :, :3] * (resized_replaceimg[:, :, 3:] / 255)
    elif replacewith == 'mosaic':
        for y in range(y1, y2, mosaicsize):
            for x in range(x1, x2, mosaicsize):
                pt1 = (x, y)
                pt2 = (min(x2, x + mosaicsize - 1), min(y2, y + mosaicsize - 1))
                color = (int(frame[y, x][0]), int(frame[y, x][1]), int(frame[y, x][2]))
                cv2.rectangle(frame, pt1, pt2, color, -1)
    elif replacewith == 'none':
        pass
    if draw_scores:
        cv2.putText(
            frame, f'{score:.2f}', (x1 + 0, y1 - 20),
            cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 255, 0)
        )


def anonymize_frame(
        dets, frame, mask_scale,
        replacewith, ellipse, draw_scores, replaceimg, mosaicsize,
        wrap: bool = False,
):
    """Anonymize the detected regions of a frame.

    With ``wrap`` (360 degree frames in equirectangular projection), boxes may
    extend beyond the left or right edge and continue on the other side.
    """
    for i, det in enumerate(dets):
        boxes, score = det[:4], det[4]
        x1, y1, x2, y2 = boxes.astype(int)
        x1, y1, x2, y2 = scale_bb(x1, y1, x2, y2, mask_scale)
        if wrap:
            def draw(img, bx1, by1, bx2, by2, score=score, i=i):
                draw_det(
                    img, score, i, bx1, by1, bx2, by2,
                    replacewith=replacewith, ellipse=ellipse, draw_scores=draw_scores,
                    replaceimg=replaceimg, mosaicsize=mosaicsize
                )
            draw_wrapped(frame, (x1, y1, x2, y2), draw)
            continue
        # Clip bb coordinates to valid frame region
        y1, y2 = max(0, y1), min(frame.shape[0] - 1, y2)
        x1, x2 = max(0, x1), min(frame.shape[1] - 1, x2)
        draw_det(
            frame, score, i, x1, y1, x2, y2,
            replacewith=replacewith,
            ellipse=ellipse,
            draw_scores=draw_scores,
            replaceimg=replaceimg,
            mosaicsize=mosaicsize
        )


def resolve_projection(projection: str, shape) -> str:
    """'flat' or 'equirect' for a frame shape; 'auto' treats 2:1 frames as 360 degree equirectangular."""
    if projection == 'auto':
        return 'equirect' if is_equirect_shape(shape) else 'flat'
    return projection


def make_detector(centerface: CenterFace, projection: str, shape):
    """Face detection function ``detect(frame, threshold) -> (dets, landmarks)`` for a projection."""
    if projection == 'equirect':
        return EquirectDetector(centerface, shape[1], shape[0])
    return centerface


def cam_read_iter(reader):
    while True:
        yield reader.get_next_data()


def video_detect(
        ipath: str,
        opath: str,
        centerface: CenterFace,
        threshold: float,
        enable_preview: bool,
        cam: bool,
        nested: bool,
        replacewith: str,
        mask_scale: float,
        ellipse: bool,
        draw_scores: bool,
        ffmpeg_config: Dict[str, str],
        replaceimg = None,
        keep_audio: bool = False,
        mosaicsize: int = 20,
        disable_progress_output = False,
        tracking: bool = True,
        tracking_frames: int = 60,
        tracking_iou: float = None,
        tracker_type: str = 'botsort',
        tracking_cmc: str = 'sparseOptFlow',
        tracking_hold: float = 0.5,
        tracking_min_detections: int = 3,
        tracking_smooth: int = 3,
        tracking_color: float = 0.08,
        tracking_color_hold: float = 2.0,
        tracking_bodies: bool = False,
        body_model: str = 'tiny',
        tracking_body_hold: float = 5.0,
        projection: str = 'auto',
):
    try:
        if 'fps' in ffmpeg_config:
            reader: imageio.plugins.ffmpeg.FfmpegFormat.Reader = imageio.get_reader(ipath, fps=ffmpeg_config['fps'])
        else:
            reader: imageio.plugins.ffmpeg.FfmpegFormat.Reader = imageio.get_reader(ipath)

        meta = reader.get_meta_data()
        _ = meta['size']
    except:
        if cam:
            print(f'Could not find video device {ipath}. Please set a valid input.')
        else:
            print(f'Could not open file {ipath} as a video file with imageio. Skipping file...')
        return

    if cam:
        nframes = None
        read_iter = cam_read_iter(reader)
    else:
        read_iter = reader.iter_data()
        nframes = reader.count_frames()
    if nested:
        bar = tqdm.tqdm(dynamic_ncols=True, total=nframes, position=1, leave=True, disable=disable_progress_output)
    else:
        bar = tqdm.tqdm(dynamic_ncols=True, total=nframes, disable=disable_progress_output)

    if opath is not None:
        _ffmpeg_config = ffmpeg_config.copy()
        #  If fps is not explicitly set in ffmpeg_config, use source video fps value
        _ffmpeg_config.setdefault('fps', meta['fps'])
        # Carry over audio from input path, use "copy" codec (no transcoding) by default
        if keep_audio and meta.get('audio_codec'):
            _ffmpeg_config.setdefault('audio_path', ipath)
            _ffmpeg_config.setdefault('audio_codec', 'copy')
        writer: imageio.plugins.ffmpeg.FfmpegFormat.Writer = imageio.get_writer(
            opath, format='FFMPEG', mode='I', **_ffmpeg_config
        )

    # 360 degree video with black bars around the picture: process only the picture
    read_iter = iter(read_iter)
    first_frame = next(read_iter, None)
    if first_frame is not None:
        read_iter = itertools.chain([first_frame], read_iter)
    area = find_equirect_area(first_frame) if projection in ('auto', 'equirect') else None
    width, height = meta['size']
    if area is not None:
        y0, y1, x0, x1 = area
        width, height = x1 - x0, y1 - y0
        print(f'Found black bars around a {width}x{height} picture; only this picture is processed.')

    def picture(frame):
        """The part of the frame that is processed (a contiguous copy if there are black bars)."""
        return frame if area is None else np.ascontiguousarray(frame[y0:y1, x0:x1])

    projection = resolve_projection(projection, (height, width))
    if projection == 'equirect':
        print('Treating input as 360 degree video in equirectangular projection.')
    detect = make_detector(centerface, projection, (height, width))
    fps = meta.get('fps', 30)

    def emit(frame, dets) -> bool:
        """Anonymize and output a frame. Returns False if the user quit the preview."""
        pic = picture(frame)
        anonymize_frame(
            dets, pic, mask_scale=mask_scale,
            replacewith=replacewith, ellipse=ellipse, draw_scores=draw_scores,
            replaceimg=replaceimg, mosaicsize=mosaicsize, wrap=projection == 'equirect'
        )
        if area is not None:
            frame[y0:y1, x0:x1] = pic

        if opath is not None:
            writer.append_data(frame)

        if enable_preview:
            cv2.imshow('Preview of anonymization results (quit by pressing Q or Escape)', frame[:, :, ::-1])  # RGB -> RGB
            if cv2.waitKey(1) & 0xFF in [ord('q'), 27]:  # 27 is the escape key code
                cv2.destroyAllWindows()
                return False
        return True

    if tracking and tracker_type == 'botsort':
        tracker = BotSortFaceTracker(
            threshold=threshold, max_gap=tracking_frames, iou_threshold=tracking_iou,
            cmc_method=tracking_cmc, frame_rate=fps, hold_seconds=tracking_hold,
            projection=projection, frame_size=(width, height),
            min_detections=tracking_min_detections, smooth_frames=tracking_smooth,
            color_threshold=tracking_color, color_hold_seconds=tracking_color_hold,
            use_bodies=tracking_bodies, body_hold_seconds=tracking_body_hold,
        )
        detect_threshold = tracker.low_threshold
        frame_buffer = deque()  # Frames waiting for the tracker to finalize their detections
    elif tracking:
        if projection == 'equirect':
            print('Note: the "simple" tracker does not support 360 degree video; use "--tracker botsort".')
        tracker = FaceTracker(
            threshold=threshold, max_gap=tracking_frames,
            iou_threshold=0.3 if tracking_iou is None else tracking_iou,
            hold_frames=int(round(tracking_hold * (fps or 30))),
            min_detections=tracking_min_detections,
        )
        detect_threshold = tracker.low_threshold
        frame_buffer = deque()  # Frames waiting for the tracker to finalize their detections
    else:
        tracker = None
        detect_threshold = threshold

    detect_bodies = None
    if tracking_bodies and tracking and tracker_type == 'botsort':
        from deface.bodies import BodyDetector, EquirectBodyDetector
        body_detector = BodyDetector(body_model)
        detect_bodies = (EquirectBodyDetector(body_detector, width, height)
                         if projection == 'equirect' else body_detector)
    elif tracking_bodies:
        print('Note: "--tracking-bodies" needs face tracking with "--tracker botsort"; ignoring it.')

    if tracker is not None:
        buffer_bytes = (tracking_frames + 1) * width * height * 3
        if buffer_bytes > 2 * 1024 ** 3:
            print(f'Note: tracking keeps {tracking_frames + 1} frames in memory '
                  f'(about {buffer_bytes / 1024 ** 3:.1f} GB at this resolution). '
                  f'Use a lower --tracking-frames value if you run out of memory.')

    keep_going = True
    for frame in read_iter:
        # Perform network inference, get bb dets but discard landmark predictions
        pic = picture(frame)
        dets, _ = detect(pic, threshold=detect_threshold)
        bodies = detect_bodies(pic, tracker.body_low_threshold) if detect_bodies is not None else None

        if tracker is None:
            keep_going = emit(frame, dets)
        else:
            frame_buffer.append(frame)
            released = tracker.update(dets, pic) if bodies is None else tracker.update(dets, pic, bodies)
            for _, final_dets in released:
                keep_going = emit(frame_buffer.popleft(), final_dets)
                if not keep_going:
                    break
        bar.update()
        if not keep_going:
            break

    if tracker is not None and keep_going:
        for _, final_dets in tracker.flush():
            if not emit(frame_buffer.popleft(), final_dets):
                break
    reader.close()
    if opath is not None:
        writer.close()
    bar.close()


def image_detect(
        ipath: str,
        opath: str,
        centerface: CenterFace,
        threshold: float,
        replacewith: str,
        mask_scale: float,
        ellipse: bool,
        draw_scores: bool,
        enable_preview: bool,
        keep_metadata: bool,
        replaceimg = None,
        mosaicsize: int = 20,
        projection: str = 'auto',
):
    full_frame = iio.imread(ipath)
    area = find_equirect_area(full_frame) if projection in ('auto', 'equirect') else None
    if area is not None:
        y0, y1, x0, x1 = area
        frame = np.ascontiguousarray(full_frame[y0:y1, x0:x1])
        print(f'Found black bars around a {x1 - x0}x{y1 - y0} picture; only this picture is processed.')
    else:
        frame = full_frame
    projection = resolve_projection(projection, frame.shape)
    if projection == 'equirect':
        print('Treating input as 360 degree image in equirectangular projection.')

    if keep_metadata:
        # Source image EXIF metadata retrieval via imageio V3 lib
        metadata = imageio.v3.immeta(ipath)
        exif_dict = metadata.get("exif", None)

    # Perform network inference, get bb dets but discard landmark predictions
    dets, _ = make_detector(centerface, projection, frame.shape)(frame, threshold=threshold)

    anonymize_frame(
        dets, frame, mask_scale=mask_scale,
        replacewith=replacewith, ellipse=ellipse, draw_scores=draw_scores,
        replaceimg=replaceimg, mosaicsize=mosaicsize, wrap=projection == 'equirect'
    )
    if area is not None:
        full_frame[y0:y1, x0:x1] = frame
    frame = full_frame

    if enable_preview:
        cv2.imshow('Preview of anonymization results (quit by pressing Q or Escape)', frame[:, :, ::-1])  # RGB -> RGB
        if cv2.waitKey(0) & 0xFF in [ord('q'), 27]:  # 27 is the escape key code
            cv2.destroyAllWindows()

    imageio.imsave(opath, frame)

    if keep_metadata:
        # Save image with EXIF metadata
        imageio.imsave(opath, frame, exif=exif_dict)

    # print(f'Output saved to {opath}')


def get_file_type(path):
    if path.startswith('<video'):
        return 'cam'
    if not os.path.isfile(path):
        return 'notfound'
    mime = mimetypes.guess_type(path)[0]
    if mime is None:
        return None
    if mime.startswith('video'):
        return 'video'
    if mime.startswith('image'):
        return 'image'
    return mime


def get_anonymized_image(frame,
                         threshold: float,
                         replacewith: str,
                         mask_scale: float,
                         ellipse: bool,
                         draw_scores: bool,
                         replaceimg = None
                         ):
    """
    Method for getting an anonymized image without CLI
    returns frame
    """

    centerface = CenterFace(in_shape=None, backend='auto')
    dets, _ = centerface(frame, threshold=threshold)

    anonymize_frame(
        dets, frame, mask_scale=mask_scale,
        replacewith=replacewith, ellipse=ellipse, draw_scores=draw_scores,
        replaceimg=replaceimg
    )

    return frame


def parse_cli_args():
    parser = argparse.ArgumentParser(description='Video anonymization by face detection', add_help=False)
    parser.add_argument(
        'input', nargs='*',
        help=f'File path(s) or camera device name. It is possible to pass multiple paths by separating them by spaces or by using shell expansion (e.g. `$ deface vids/*.mp4`). Alternatively, you can pass a directory as an input, in which case all files in the directory will be used as inputs. If a camera is installed, a live webcam demo can be started by running `$ deface cam` (which is a shortcut for `$ deface -p \'<video0>\'`.')
    parser.add_argument(
        '--output', '-o', default=None, metavar='O',
        help='Output file name. Defaults to input path + postfix "_anonymized".')
    parser.add_argument(
        '--thresh', '-t', default=0.2, type=float, metavar='T',
        help='Detection threshold (tune this to trade off between false positive and false negative rate). Default: 0.2.')
    parser.add_argument(
        '--scale', '-s', default=None, metavar='WxH',
        help='Downscale images for network inference to this size (format: WxH, example: --scale 640x360).')
    parser.add_argument(
        '--preview', '-p', default=False, action='store_true',
        help='Enable live preview GUI (can decrease performance).')
    parser.add_argument(
        '--boxes', default=False, action='store_true',
        help='Use boxes instead of ellipse masks.')
    parser.add_argument(
        '--draw-scores', default=False, action='store_true',
        help='Draw detection scores onto outputs.')
    parser.add_argument(
        '--disable-progress-output', default=False, action='store_true',
        help='Disable video progress output to console.')
    parser.add_argument(
        '--mask-scale', default=1.3, type=float, metavar='M',
        help='Scale factor for face masks, to make sure that masks cover the complete face. Default: 1.3.')
    parser.add_argument(
        '--replacewith', default='blur', choices=['blur', 'solid', 'none', 'img', 'mosaic'],
        help='Anonymization filter mode for face regions. "blur" applies a strong gaussian blurring, "solid" draws a solid black box, "none" does leaves the input unchanged, "img" replaces the face with a custom image and "mosaic" replaces the face with mosaic. Default: "blur".')
    parser.add_argument(
        '--replaceimg', default='replace_img.png',
        help='Anonymization image for face regions. Requires --replacewith img option.')
    parser.add_argument(
        '--mosaicsize', default=20, type=int, metavar='width',
        help='Setting the mosaic size. Requires --replacewith mosaic option. Default: 20.')
    parser.add_argument(
        '--keep-audio', '-k', default=False, action='store_true',
        help='Keep audio from video source file and copy it over to the output (only applies to videos).')
    parser.add_argument(
        '--ffmpeg-config', default={"codec": "libx264"}, type=json.loads,
        help='FFMPEG config arguments for encoding output videos. This argument is expected in JSON notation. For a list of possible options, refer to the ffmpeg-imageio docs. Default: \'{"codec": "libx264"}\'.'
    )  # See https://imageio.readthedocs.io/en/stable/format_ffmpeg.html#parameters-for-saving
    parser.add_argument(
        '--backend', default='auto', choices=['auto', 'onnxrt', 'opencv'],
        help='Backend for ONNX model execution. Default: "auto" (prefer onnxrt if available).')
    parser.add_argument(
        '--execution-provider', '--ep', default=None, metavar='EP',
        help='Override onnxrt execution provider (see https://onnxruntime.ai/docs/execution-providers/). If not specified, the presumably fastest available one will be automatically selected. Only used if backend is onnxrt.')
    parser.add_argument(
        '--version', action='version', version=__version__,
        help='Print version number and exit.')
    parser.add_argument(
        '--keep-metadata', '-m', default=False, action='store_true',
        help='Keep metadata of the original image. Default : False.')
    parser.add_argument(
        '--projection', default='auto', choices=['auto', 'flat', 'equirect'],
        help='Projection of the input. "equirect" is for 360 degree videos and photos in equirectangular projection: faces are detected in undistorted perspective views, tracking follows the camera rotation, and masks wrap around the left and right edge. "auto" treats inputs with an aspect ratio of exactly 2:1 as equirectangular. Default: "auto".')
    parser.add_argument(
        '--tracking', default='on', choices=['on', 'off'],
        help='Track faces over video frames, so that faces that are briefly missed by the detector are still anonymized. Default: "on".')
    parser.add_argument(
        '--tracker', default='botsort', choices=['botsort', 'simple'],
        help='Face tracking algorithm. "botsort" uses BoT-SORT (Kalman filter motion model, camera motion compensation and optimal two-stage matching), "simple" uses a lightweight tracker based on box overlap only. Default: "botsort".')
    parser.add_argument(
        '--tracking-cmc', default='sparseOptFlow', choices=['sparseOptFlow', 'orb', 'sift', 'ecc', 'none'],
        help='Camera motion compensation method of the "botsort" tracker. "sparseOptFlow" is fast and robust, "orb" and "sift" match image features, "ecc" is the most precise but very slow, "none" disables it (for static cameras). Default: "sparseOptFlow".')
    parser.add_argument(
        '--tracking-frames', default=60, type=int, metavar='N',
        help='Look-ahead buffer of the face tracking: maximum number of consecutive frames in which a tracked face may be missed and still be anonymized by interpolating between its detections, and how far backward tracking reaches. Output is delayed by N frames, and N frames are kept in memory. Default: 60.')
    parser.add_argument(
        '--tracking-hold', default=0.5, type=float, metavar='SECONDS',
        help='How long a tracked face that is lost (and not found again) is still anonymized, following its predicted motion. Also limits how long a face is anonymized before it is first detected (except for faces found in the first 2 x SECONDS of the video, which are anonymized from the first frame on). Default: 0.5.')
    parser.add_argument(
        '--tracking-min-detections', default=3, type=int, metavar='K',
        help='Faces that are detected in fewer than K frames (counting the look-ahead buffer) are not anonymized: these are mostly false positives. Use 1 to anonymize every detection above the threshold, as without tracking. Default: 3.')
    parser.add_argument(
        '--tracking-color', default=0.08, type=float, metavar='DIFF',
        help='Colour check: when a tracked face is not detected in a frame, compare the colours where it was in the previous frame with the same place in this frame (following the camera motion). If the mean colour difference (0-1) is at most DIFF, the face is considered still there and stays anonymized. 0 disables the colour check. Only with "--tracker botsort". Default: 0.08.')
    parser.add_argument(
        '--tracking-color-hold', default=2.0, type=float, metavar='SECONDS',
        help='Maximum time the colour check keeps a face that is no longer detected. Default: 2.')
    parser.add_argument(
        '--tracking-bodies', default='off', choices=['on', 'off'],
        help='Experimental: also detect and track persons (bodies), link each face to the body it belongs to, and keep anonymizing the face at its place on the body when the face detector loses it (e.g. when the person turns away). Downloads a person detection model on first use (see --body-model) and roughly doubles the processing time. Only with "--tracker botsort". Default: "off".')
    parser.add_argument(
        '--body-model', default='tiny', metavar='MODEL',
        help='Person detection model for "--tracking-bodies": "nano" (4 MB, fastest), "tiny" (20 MB) or "s" (36 MB, most accurate), YOLOX models downloaded on first use, or the path of a YOLOX ONNX file. Default: "tiny".')
    parser.add_argument(
        '--tracking-body-hold', default=5.0, type=float, metavar='SECONDS',
        help='With "--tracking-bodies": how long (at most) a face is placed on its body before or after it was detected. Default: 5.')
    parser.add_argument(
        '--tracking-smooth', default=3, type=int, metavar='FRAMES',
        help='Smooth the position and size of the masks of tracked faces over FRAMES frames before and after (following the camera motion), so that their shape changes gradually instead of jittering from frame to frame. The mask still covers the detected face. 0 disables smoothing. Only with "--tracker botsort". Default: 3.')
    parser.add_argument(
        '--tracking-iou', default=None, type=float, metavar='IOU',
        help='Minimum overlap (intersection over union) between a detection and the predicted position of a tracked face to consider them the same face. Lower values allow faster motion but increase the risk of confusing faces. Default: 0.2 for "botsort", 0.3 for "simple".')
    parser.add_argument('--help', '-h', action='help', help='Show this help message and exit.')

    args = parser.parse_args()

    if len(args.input) == 0:
        parser.print_help()
        print('\nPlease supply at least one input path.')
        exit(1)

    if args.tracking_frames < 0:
        parser.error('--tracking-frames must be >= 0')
    if args.tracking_hold < 0:
        parser.error('--tracking-hold must be >= 0')
    if args.tracking_min_detections < 1:
        parser.error('--tracking-min-detections must be >= 1')
    if args.tracking_smooth < 0:
        parser.error('--tracking-smooth must be >= 0')
    if not 0 <= args.tracking_color <= 1:
        parser.error('--tracking-color must be between 0 and 1')
    if args.tracking_color_hold < 0:
        parser.error('--tracking-color-hold must be >= 0')
    if args.tracking_body_hold < 0:
        parser.error('--tracking-body-hold must be >= 0')

    if args.input == ['cam']:  # Shortcut for webcam demo with live preview
        args.input = ['<video0>']
        args.preview = True

    return args


def main():
    args = parse_cli_args()
    ipaths = []

    # add files in folders
    for path in args.input:
        if os.path.isdir(path):
            for file in os.listdir(path):
                ipaths.append(os.path.join(path,file))
        else:
            # Either a path to a regular file, the special 'cam' shortcut
            # or an invalid path. The latter two cases are handled below.
            ipaths.append(path)

    
    base_opath = args.output
    replacewith = args.replacewith
    enable_preview = args.preview
    draw_scores = args.draw_scores
    threshold = args.thresh
    ellipse = not args.boxes
    mask_scale = args.mask_scale
    keep_audio = args.keep_audio
    ffmpeg_config = args.ffmpeg_config
    backend = args.backend
    in_shape = args.scale
    execution_provider = args.execution_provider
    mosaicsize = args.mosaicsize
    keep_metadata = args.keep_metadata
    replaceimg = None
    disable_progress_output = args.disable_progress_output
    tracking = args.tracking == 'on'
    tracking_frames = args.tracking_frames
    tracking_iou = args.tracking_iou
    tracker_type = args.tracker
    tracking_cmc = args.tracking_cmc
    tracking_hold = args.tracking_hold
    tracking_min_detections = args.tracking_min_detections
    tracking_smooth = args.tracking_smooth
    tracking_color = args.tracking_color
    tracking_color_hold = args.tracking_color_hold
    tracking_bodies = args.tracking_bodies == 'on'
    body_model = args.body_model
    tracking_body_hold = args.tracking_body_hold
    projection = args.projection

    if in_shape is not None:
        w, h = in_shape.split('x')
        in_shape = int(w), int(h)
    if replacewith == "img":
        replaceimg = imageio.imread(args.replaceimg)
        print(f'After opening {args.replaceimg} shape: {replaceimg.shape}')


    # TODO: scalar downscaling setting (-> in_shape), preserving aspect ratio
    centerface = CenterFace(in_shape=in_shape, backend=backend, override_execution_provider=execution_provider)

    multi_file = len(ipaths) > 1
    if multi_file:
        ipaths = tqdm.tqdm(ipaths, position=0, dynamic_ncols=True, desc='Batch progress')

    for ipath in ipaths:
        opath = base_opath
        if ipath == 'cam':
            ipath = '<video0>'
            enable_preview = True
        filetype = get_file_type(ipath)
        is_cam = filetype == 'cam'
        if opath is None and not is_cam:
            root, ext = os.path.splitext(ipath)
            opath = f'{root}_anonymized{ext}'
        print(f'Input:  {ipath}\nOutput: {opath}')
        if opath is None and not enable_preview:
            print('No output file is specified and the preview GUI is disabled. No output will be produced.')
        if filetype == 'video' or is_cam:
            video_detect(
                ipath=ipath,
                opath=opath,
                centerface=centerface,
                threshold=threshold,
                cam=is_cam,
                replacewith=replacewith,
                mask_scale=mask_scale,
                ellipse=ellipse,
                draw_scores=draw_scores,
                enable_preview=enable_preview,
                nested=multi_file,
                keep_audio=keep_audio,
                ffmpeg_config=ffmpeg_config,
                replaceimg=replaceimg,
                mosaicsize=mosaicsize,
                disable_progress_output=disable_progress_output,
                tracking=tracking,
                tracking_frames=tracking_frames,
                tracking_iou=tracking_iou,
                tracker_type=tracker_type,
                tracking_cmc=tracking_cmc,
                tracking_hold=tracking_hold,
                tracking_min_detections=tracking_min_detections,
                tracking_smooth=tracking_smooth,
                tracking_color=tracking_color,
                tracking_color_hold=tracking_color_hold,
                tracking_bodies=tracking_bodies,
                body_model=body_model,
                tracking_body_hold=tracking_body_hold,
                projection=projection,
            )
        elif filetype == 'image':
            image_detect(
                ipath=ipath,
                opath=opath,
                centerface=centerface,
                threshold=threshold,
                replacewith=replacewith,
                mask_scale=mask_scale,
                ellipse=ellipse,
                draw_scores=draw_scores,
                enable_preview=enable_preview,
                keep_metadata=keep_metadata,
                replaceimg=replaceimg,
                mosaicsize=mosaicsize,
                projection=projection,
            )
        elif filetype is None:
            print(f'Can\'t determine file type of file {ipath}. Skipping...')
        elif filetype == 'notfound':
            print(f'File {ipath} not found. Skipping...')
        else:
            print(f'File {ipath} has an unknown type {filetype}. Skipping...')


if __name__ == '__main__':
    main()
