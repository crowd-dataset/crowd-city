"""Settings of the tests against lidar (tools/full_run/lidar/), also reported with the methods."""
BOOTSTRAP = 2000                    # resamples of recordings behind every interval of the lidar tests
SPEED_BINS = (1.0, 1.8)             # m/s: the average derivative is the mean of the slopes within these bins
STATURE_FACTORS = (0.95, 1.05)      # all box heights times these: response to a wrong assumed stature
SHIFT_FACTORS = (0.90, 0.95, 1.05, 1.10)   # sideways motion of every pedestrian times these: response to a shift
# Argoverse 2
MINIMUM_SECONDS_IN_VIEW = 3.0       # pedestrians annotated and in view for at least this long
VIDEO_HZ = 10                       # front-centre images nearest to the annotated sweeps
ALL_IMAGES_HZ = 20                  # rerun with all front-centre images
HALF_WINDOW_SECONDS = 0.5           # of the central difference that gives the speed of a pedestrian from the cuboids
