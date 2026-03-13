import os
import os.path as op
import mne
import numpy as np

# -------- SETTINGS --------
pre_buffer  = 0.05  # seconds BEFORE jump
post_buffer = 0.05 # seconds AFTER jump
threshold_pt = 10e-12
min_channels = 10

# -------- LOAD DATA --------
topdir = '/data/MEGLANG/SPIN/Raw_data/SPIN_MEG/C109/'
fname = op.join(topdir, 'GOPAVXNI_SPiN_20260213_001.ds')

raw = mne.io.read_raw_ctf(
    fname,
    preload=True,
    system_clock='ignore',
    clean_names=True
)
raw.pick_types(meg=True, ref_meg=False)

sfreq = raw.info['sfreq']


# -------- DETECT GLOBAL JUMPS --------
diff_data = np.diff(raw._data, axis=1)
jump_mask = np.abs(diff_data) > threshold_pt
jump_counts = jump_mask.sum(axis=0)

artifact_points = np.where(jump_counts > min_channels)[0]

# Cluster detections
buffer = int(0.5 * sfreq)
cleaned_points = []
last = -buffer

for pt in artifact_points:
    if pt - last > buffer:
        cleaned_points.append(pt)
        last = pt

samp_onsets = np.array(cleaned_points)

# for recycler jumps, finds first part of paired jumps
samp_onsets = samp_onsets[::2] 

print(f"Detected {len(samp_onsets)} large artifacts.")

if len(samp_onsets) == 0:
    print("No artifacts detected.")
    clean_raw = raw.copy()

else:
    # -------- BUILD REMOVAL WINDOWS --------
    pre_samp  = int(pre_buffer * sfreq)
    post_samp = int(post_buffer * sfreq)

    bad_segments = []
    for onset in samp_onsets:
        start = max(0, onset - pre_samp)
        stop  = min(raw.n_times, onset + post_samp)
        bad_segments.append((start, stop))

    # -------- MERGE OVERLAPPING WINDOWS --------
    merged = []
    for start, stop in sorted(bad_segments):
        if not merged:
            merged.append([start, stop])
        else:
            prev_start, prev_stop = merged[-1]
            if start <= prev_stop:
                merged[-1][1] = max(prev_stop, stop)
            else:
                merged.append([start, stop])

    # -------- EXTRACT GOOD SEGMENTS --------
    good_segments = []
    prev_end = 0

    for start, stop in merged:
        if start > prev_end:
            good_segments.append((prev_end, start))
        prev_end = stop

    if prev_end < raw.n_times:
        good_segments.append((prev_end, raw.n_times))

    print(f"Keeping {len(good_segments)} clean segments.")

    # -------- CONCATENATE CLEAN DATA --------
    clean_pieces = []

    for start, stop in good_segments:
        piece = raw.copy().crop(
            tmin=start / sfreq,
            tmax=(stop - 1) / sfreq
        )
        clean_pieces.append(piece)

    clean_raw = mne.concatenate_raws(clean_pieces)

# -------- HIGH-PASS AFTER STITCHING --------
clean_raw.filter(1., None)

# -------- SAVE --------
# stitched_fname = op.join(
#     topdir,
#     'GOPAVXNI_SPiN_20260213_001_stitched3.fif'
# )
# clean_raw.save(stitched_fname, overwrite=True)

# print("Saved stitched file.")
