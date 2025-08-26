#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
import cv2

# Camera parameters
field_of_view = np.radians(60)
w, h = 1920, 1080
focal_length = w / (2 * np.tan(field_of_view/2))

# Synthetic data
X, Y = 0.0, 0.0
Z_depth = np.linspace(0.1, 50, 1000)
M_accurate = np.array([[X, Y, Z] for Z in Z_depth]).astype("float")

# Intrinsic and extrinsic parameters
K = np.array([[focal_length, 0, w/2],
              [0, focal_length, h/2],
              [0, 0, 1]]).astype("float")
R = np.eye(3)

# Two-camera linear setup (baseline = 1m)
T1_linear = np.array([0.5, 0, 0]).astype("float")
T2_linear = np.array([-0.5, 0, 0]).astype("float")

# Three-camera linear setup (0.5m spacing, total span = 1m)
T1_linear3 = np.array([0.5, 0, 0]).astype("float")
T2_linear3 = np.array([0, 0, 0]).astype("float")
T3_linear3 = np.array([-0.5, 0, 0]).astype("float")

# Three-camera triangular setup (equilateral triangle, side length = 1m)
T1_tri = np.array([0.5, 0, 0]).astype("float")
T2_tri = np.array([-0.5, 0, 0]).astype("float")
T3_tri = np.array([0, np.sqrt(3)/2, 0]).astype("float")  # ~[0, 0.866, 0]

# Projection matrices
P1_linear = K @ np.hstack((R, -R @ T1_linear.reshape(3,1)))
P2_linear = K @ np.hstack((R, -R @ T2_linear.reshape(3,1)))
P1_linear3 = K @ np.hstack((R, -R @ T1_linear3.reshape(3,1)))
P2_linear3 = K @ np.hstack((R, -R @ T2_linear3.reshape(3,1)))
P3_linear3 = K @ np.hstack((R, -R @ T3_linear3.reshape(3,1)))
P1_tri = K @ np.hstack((R, -R @ T1_tri.reshape(3,1)))
P2_tri = K @ np.hstack((R, -R @ T2_tri.reshape(3,1)))
P3_tri = K @ np.hstack((R, -R @ T3_tri.reshape(3,1)))

def point_projection(K, R, T, M):
    P_camera_coords = R @ M.T - R @ T.reshape(3,1)
    projected = K @ P_camera_coords
    return (projected[:2]/(projected[2] + 1e-14)).T

def triangulate_points_linear(P1, P2, M1, M2):
    M_3d = cv2.triangulatePoints(P1, P2, M1.T, M2.T)
    return (M_3d[:3]/(M_3d[3] + 1e-14)).T

def triangulate_points_triangular(Ps, Ms):
    num_points = Ms[0].shape[0]
    M_3d = np.zeros((num_points, 3))
    for i in range(num_points):
        A = np.zeros((len(Ps) * 2, 4))
        for j, (P, m) in enumerate(zip(Ps, Ms)):
            u, v = m[i]
            A[2*j] = u * P[2] - P[0]
            A[2*j + 1] = v * P[2] - P[1]
        _, _, Vt = np.linalg.svd(A)
        M_3d[i] = Vt[-1, :3] / Vt[-1, 3]
    return M_3d

def monte_carlo_uncertainty(Ps, Ms, M_accurate, num_samples=1000, noise_std=1.5):
    num_points = M_accurate.shape[0]
    errors = np.zeros((num_samples, num_points, 3))
    for i in range(num_samples):
        noisy_Ms = [M + np.random.normal(0, noise_std, M.shape) for M in Ms]
        if len(Ps) == 2:
            M_noisy = triangulate_points_linear(Ps[0], Ps[1], noisy_Ms[0], noisy_Ms[1])
        else:
            M_noisy = triangulate_points_triangular(Ps, noisy_Ms)
        errors[i] = M_noisy - M_accurate
    mean_errors = np.mean(errors, axis=0)
    std_errors = np.std(errors, axis=0)
    return mean_errors, std_errors

# Project points
M1_linear = point_projection(K, R, T1_linear, M_accurate)
M2_linear = point_projection(K, R, T2_linear, M_accurate)
M1_linear3 = point_projection(K, R, T1_linear3, M_accurate)
M2_linear3 = point_projection(K, R, T2_linear3, M_accurate)
M3_linear3 = point_projection(K, R, T3_linear3, M_accurate)
M1_tri = point_projection(K, R, T1_tri, M_accurate)
M2_tri = point_projection(K, R, T2_tri, M_accurate)
M3_tri = point_projection(K, R, T3_tri, M_accurate)

# Run Monte Carlo for all setups
mean_errors_linear, std_errors_linear = monte_carlo_uncertainty(
    [P1_linear, P2_linear], [M1_linear, M2_linear], M_accurate)
mean_errors_linear3, std_errors_linear3 = monte_carlo_uncertainty(
    [P1_linear3, P2_linear3, P3_linear3], [M1_linear3, M2_linear3, M3_linear3], M_accurate)
mean_errors_tri, std_errors_tri = monte_carlo_uncertainty(
    [P1_tri, P2_tri, P3_tri], [M1_tri, M2_tri, M3_tri], M_accurate)

# Compute reconstruction error
reconstruction_error_linear = np.linalg.norm(mean_errors_linear, axis=1)
reconstruction_error_linear3 = np.linalg.norm(mean_errors_linear3, axis=1)
reconstruction_error_tri = np.linalg.norm(mean_errors_tri, axis=1)

# Plotting
plt.figure(figsize=(15, 5))

# Plot sigma Z
plt.plot(Z_depth, std_errors_linear[:, 2], label='Linear (2 cameras, σZ)')
plt.plot(Z_depth, std_errors_linear3[:, 2], label='Linear (3 cameras, σZ)')
plt.plot(Z_depth, std_errors_tri[:, 2], label='Triangular (3 cameras, σZ)')
plt.title('Accuracy (σZ) vs. Z Position (Baseline = 1m, Resolution = 1920x1080)')
plt.xlabel('Z (meters)')
plt.ylabel('Standard Deviation (σZ, meters)')
plt.legend()
plt.grid(True)

# Plot re
plt.tight_layout()
plt.show()