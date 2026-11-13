"""The experimental tables from the report (Figures 5 and 8), 10 runs each."""
import numpy as np

# Figure 5: odometry phase, final position at node n5
ODOMETRY_XY = np.array([
    [-1833, -3771], [-1855, -3674], [-1862, -3668], [-1830, -3790], [-1852, -3676],
    [-1864, -3663], [-1853, -3799], [-1874, -3659], [-1844, -3680], [-1850, -3681],
], dtype=float)
ODOMETRY_D = np.array([87.6641318, 89.1964125, 89.4035793, 98.6154146, 89.8053451,
                       92.3579991, 85.5862138, 90.7854614, 92.9569793, 87.7838254])
ODOMETRY_T = np.array([141.6, 141.6, 141.0, 140.4, 141.0, 141.0, 141.4, 141.6, 140.6, 142.2])

# Figure 8: tracking phase, final position at node n6
TRACKING_XY = np.array([
    [-3278, 78], [-3266, 105], [-3273, 60], [-3296, 52], [-3266, 108],
    [-3340, 26], [-3294, 51], [-3275, 70], [-3269, 99], [-3274, 71],
], dtype=float)
TRACKING_D = np.array([91.7877988, 93.7443332, 105.801701, 94.260278, 93.2148057,
                       98.6559679, 96.3327566, 98.478424, 92.1791734, 98.7927123])
TRACKING_T = np.array([79.8, 81.0, 89.4, 85.8, 76.2, 91.8, 84.0, 73.8, 74.4, 91.8])

# Values printed in the report's Section IV
REPORTED = {
    "odometry": {"mean_distance": 90.42, "std_distance": 3.44, "mean_time": 141.2,
                 "std_time": 0.51, "covariance": -1.47, "correlation": -0.84},
    "tracking": {"mean_distance": 96.32, "std_distance": 4.05, "mean_time": 82.8,
                 "std_time": 6.5, "covariance": 17.09, "correlation": 9.77},
}
