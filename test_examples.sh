#!/bin/bash
set -e

# Script that tests black-box tests deface with examples.
# Before running, install deface and cd to the repo root


# Show help, checking if the main script runs without errors
deface --help

# Create a temporary directory for outputs
tmpdir=$(mktemp -d -t deface-XXXXXXXXXX)

# Test deface with the example image, write output to temporary directory
deface ./examples/city.jpg -o ${tmpdir}/city_anonymized.jpg

# Create a short test video from the example image (panning, with blurred frames
# in which the detector misses faces) and anonymize it with and without tracking
python -c "
import sys, cv2, numpy as np, imageio.v2 as iio
img = iio.imread('./examples/city.jpg')
w = img.shape[1]
writer = iio.get_writer(sys.argv[1], fps=10, codec='libx264', macro_block_size=1)
for i in range(10):
    frame = np.ascontiguousarray(img[:, 4 * i:w - 64 + 4 * i])
    writer.append_data(cv2.blur(frame, (25, 25)) if i % 4 == 2 else frame)
writer.close()
" ${tmpdir}/video.mp4
deface ${tmpdir}/video.mp4 -o ${tmpdir}/video_anonymized.mp4 --disable-progress-output
deface ${tmpdir}/video.mp4 -o ${tmpdir}/video_anonymized_notracking.mp4 --tracking off --disable-progress-output
deface ${tmpdir}/video.mp4 -o ${tmpdir}/video_anonymized_tracking5.mp4 --tracking-frames 5 --disable-progress-output
deface ${tmpdir}/video.mp4 -o ${tmpdir}/video_anonymized_simple.mp4 --tracker simple --disable-progress-output
deface ${tmpdir}/video.mp4 -o ${tmpdir}/video_anonymized_orb.mp4 --tracking-cmc orb --disable-progress-output
deface ${tmpdir}/video.mp4 -o ${tmpdir}/video_anonymized_nocmc.mp4 --tracking-cmc none --disable-progress-output

# 360 degree video in equirectangular projection (2:1, detected automatically): the
# camera turns, so faces cross the left/right edge of the frame
python -c "
import sys, cv2, numpy as np, imageio.v2 as iio
img = cv2.resize(iio.imread('./examples/city.jpg'), (1024, 512))
writer = iio.get_writer(sys.argv[1], fps=10, codec='libx264', macro_block_size=1)
for i in range(10):
    writer.append_data(np.ascontiguousarray(np.roll(img, 40 * i, axis=1)))
writer.close()
" ${tmpdir}/video360.mp4
deface ${tmpdir}/video360.mp4 -o ${tmpdir}/video360_anonymized.mp4 --disable-progress-output
deface ${tmpdir}/video360.mp4 -o ${tmpdir}/video360_anonymized_flat.mp4 --projection flat --disable-progress-output
deface ./examples/city.jpg -o ${tmpdir}/city_equirect.jpg --projection equirect

# Experimental body tracking (downloads the 4 MB "nano" person detection model on first use)
deface ${tmpdir}/video.mp4 -o ${tmpdir}/video_anonymized_bodies.mp4 --tracking-bodies on --body-model nano --disable-progress-output
deface ${tmpdir}/video360.mp4 -o ${tmpdir}/video360_anonymized_bodies.mp4 --tracking-bodies on --body-model nano --disable-progress-output

# TODO: Add more tests (different EPs)
