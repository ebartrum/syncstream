#!/usr/bin/env bash
# The re-angling examples of the project page, with the same source clips, captions, cameras and lengths.
# Run from the repository root:  bash examples/reangle_examples.sh   (outputs in results/examples/)
set -e
E=examples
run() {   # run <section> <clip> <output name> <frames> <camera args...>
    local section=$1 clip=$2 name=$3 frames=$4; shift 4
    python reangle.py --video $E/videos/$clip.mp4 --prompt_file $E/captions/$clip.txt --num_frames $frames "$@" \
        --output_dir results/examples/$section --name $name
}

# Re-angling with fixed cameras (81 frames): 30 deg azimuth, 20 deg elevation, dolly
run fixed market       market_az        81 --camera az
run fixed runway       runway_az        81 --camera az
run fixed experiment   experiment_el    81 --camera el
run fixed martial_arts martial_arts_dis 81 --camera dis

# Long video re-angling, eight fixed cameras on a 30 deg cone around the source camera (209 and 129 frames)
run long bike bike_right 209 --camera az
run long quartet quartet_right 129 --trajectory $E/cameras/cone30_right.json
for dir in left up down upleft upright downleft downright; do
    run long bike    bike_$dir    209 --trajectory $E/cameras/cone30_$dir.json
    run long quartet quartet_$dir 129 --trajectory $E/cameras/cone30_$dir.json
done

# Re-angling with a moving camera: a 120 deg orbit at 0.75 deg per frame (161 frames)
run moving motorcycle motorcycle_orbit 161 --trajectory "assets/trajectories/orbit_yaw_-60_to_60_161f.json"
run moving skyline    skyline_orbit    161 --trajectory "assets/trajectories/orbit_yaw_-60_to_60_161f.json"
run moving podcaster  podcaster_orbit  161 --trajectory "assets/trajectories/orbit_yaw_60_to_-60_161f.json"
run moving workshop   workshop_orbit   161 --trajectory "assets/trajectories/orbit_yaw_60_to_-60_161f.json"
