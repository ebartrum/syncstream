#!/usr/bin/env bash
# The text-to-two-view results of the project page, with the same prompts, cameras and lengths.
# Run from the repository root:  bash examples/t2mv_examples.sh   (outputs in results/examples/)
set -e
E=examples
run() {   # run <section> <prompt> <output name> <frames> <camera args...>
    local section=$1 prompt=$2 name=$3 frames=$4; shift 4
    python t2mv.py --prompt_file $E/prompts/$prompt.txt --num_frames $frames "$@" \
        --output_dir results/examples/$section --name $name
}

# Fixed cameras (81 frames): 30 deg azimuth, 20 deg elevation, dolly
run t2mv_fixed couple     couple_az     81 --camera az
run t2mv_fixed florist    florist_az    81 --camera az
run t2mv_fixed curly_hair curly_hair_el 81 --camera el
run t2mv_fixed tropical   tropical_dis  81 --camera dis

# Moving target camera: a 120 deg orbit at 0.75 deg per frame (161 frames)
run t2mv_moving clownfish clownfish_orbit 161 --trajectory "assets/trajectories/orbit_yaw_-60_to_60_161f.json"
run t2mv_moving fountain  fountain_orbit  161 --trajectory "assets/trajectories/orbit_yaw_60_to_-60_161f.json"

# Long videos (481 frames, 30 s at 16 fps)
run t2mv_long greek     greek_dolly4m 481 --trajectory $E/cameras/dolly_4m.json
run t2mv_long workbench workbench_az  481 --camera az
run t2mv_long candles   candles_el    481 --camera el
