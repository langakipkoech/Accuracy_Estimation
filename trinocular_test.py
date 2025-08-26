#!/usr/bin/env python3

import numpy as np
import cv2
import matplotlib.pyplot as plt


# projection functions
def project_point_linear(points_3d, K, R, T):
    ''' 
    points_3d: 3D points in world coordinates 
    K: intrinsic matrix
    R: rotation matrix
    T: translation vector 
    '''
    P_cam_coords = R @ points_3d.T - R @ T.reshape(3, 1)
    projected_points = K @ P_cam_coords
    return (projected_points[:2]/(projected_points[2] + 1e-14)).T

#point triangulation functions
def triangulate_points_linear(P1,P2, point_1, point_2):
    ''' 
    P1: projection matrix for image 1 (shape (3, 4))
    P2: projection matrix for image 2 (shape (3, 4))
    point_1: 2D point in image 1 
    point_2: 2D point in image 2 
    '''   
    pt1 = point_1.T
    pt2 = point_2.T
    
    #if pt1.shape[0] != 2 or pt2.shape[0] != 2:
        #raise ValueError("Invalid input shapes for triangulation")

    triangulated_points = cv2.triangulatePoints(P1, P2, pt1, pt2)

    return (triangulated_points[:3]/(triangulated_points[3] + 1e-14)).T

# triangulate points and solve the LSQ problem using SVD
def triangulate_points_svd(Ps, Ms):
    '''
    Ps: list of projection matrices for each camera
    Ms: list of 2D points in each camera
    '''
    num_points = Ms[0].shape[0]
    #points to be triangulated
    Estimated_3d_points = np.zeros((num_points, 3), dtype=np.float32)
    for i in range(num_points):
        # build matrix A to be solved usng svd
        A = np.zeros((len(Ps)*2, 4))
        for j, (P, M) in enumerate(zip(Ps, Ms)):
            u, v = M[i]
            A[2 * j] = u * P[2] - P[0]
            A[2*j + 1] = v * P[2] - P[1]
            # solve using svd
        _,_, Vt = np.linalg.svd(A)
        if np.any(np.isnan(Vt)) or np.any(np.isinf(Vt)):
            Estimated_3d_points[i] = np.nan
        else:
            Estimated_3d_points[i] = Vt[-1, :3] / (Vt[-1, 3] + 1e-14)
    return Estimated_3d_points
    
#enhance error estimation by adding noise
def monte_carlo_uncertainty(Ps, Ms, M_accurate, iterations=1500, noise_std=1.0):

    '''
    Ps: list of projection matrices for each camera
    Ms: list of 2D points in each camera
    M_accurate: accurate 3D points in world coordinates
    iterations: number of Monte Carlo iterations
    noise_std: standard deviation of the noise to be added to the 2D points
    '''
    
    #hceck shape of projected points
    if Ms[0].shape != (100, 2) or Ms[1].shape!= (100, 2):
        raise ValueError("Ms should be a list of 2D points with shape (num_points, 2)")
    
    
    
    num_points = Ms[0].shape[0]
    std_uncertainties = np.zeros((iterations, num_points, 3))
    for i in range(iterations):
        noisy_Ms = [M + np.random.normal(0, noise_std, M.shape) 
                    for M in Ms]
        #check len of Projection matrices
        if len(Ps) == 2:
            M_noisy = triangulate_points_linear(Ps[0], Ps[1], noisy_Ms[0], noisy_Ms[1])
        else:
            M_noisy = triangulate_points_svd(Ps, noisy_Ms)
            
        std_uncertainties[i] = M_noisy - M_accurate
        
        
    return np.nanstd(std_uncertainties, axis=0)

# check if points is equilateral
def is_equilateral(points):
    
    '''
    check if the given points form an equilateral triangle'''
    if len(points) != 3:
        raise ValueError("Points should be a list of 3D points with shape (3, 3)")
    # compute distances between points
    dist1 = np.linalg.norm(points[0] - points[1])
    dist2 = np.linalg.norm(points[1] - points[2])
    dist3 = np.linalg.norm(points[2] - points[0])
    
    #check if equal and use np.isclose due to floating point precision
    if np.isclose(dist1, dist2) and np.isclose(dist2, dist3) and np.isclose(dist3, dist1):
        return True
    else:
        return False

#perfomance improvment in percentage 
'''Function that computes perfomance improvement
'''
def performance_improvement(uncertainty_before, uncertainty_after): 
    
    ''' Percentage error improvement in estimation error'''
    percentage_improvement = np.abs(((uncertainty_before - uncertainty_after) / uncertainty_before) * 100)
    
    return percentage_improvement

# uncertainty in depth estimation due to measurement angle for binocular
def relative_dist_error(rho, delta_phi_deg):
    '''
    rho -> ratio betweem depth and baseline 
    delta_phi_rad -> measurement angle in degrees
    '''
    #convert degree to radians
    delta_phi_rad = np.radians(delta_phi_deg)
    numerator = (1.0 + rho ** 2) * np.tan(delta_phi_rad)
    denominator = rho * (1 - rho * np.tan(delta_phi_rad))
    return (numerator/denominator)

# relative distance error for b measurements
def relative_dist_error_n(rho, delta_phi_deg, n):
    '''
    rho -> baseline depth ratio
    delta_phi_deg -> measurement angle in degrees
    n -> number of cameras
    '''
    delta_phi_rads = np.radians(delta_phi_deg)
    num = (1 + rho ** 2) * np.tan(delta_phi_rads)
    denom = rho * (1 - rho * np.tan(delta_phi_rads))

    '''Measurements are based on Central Limit Theorem which states that uncertainty decreases with the square root of the number of measurements
    '''
    return ((num / denom) ** (1/np.sqrt(n)))

def varying_baseline(baseline_list, R, K, points_3d):
    
    std_uncertainty_baseline_list = []
    
    for b in baseline_list:
        #build camera matrix
        camera_T1 = np.array([b, 0, 0], dtype=np.float32)
        camera_T2 = np.array([-b, 0, 0], dtype=np.float32) 
        
        #projection matrices
        P1_baseline = K @ np.hstack((R, -R @ camera_T1.reshape(3, 1)))
        P2_baseline = K @ np.hstack((R, -R @ camera_T2.reshape(3, 1)))
        
        #project points to 2d image plane
        M1_baseline = project_point_linear(points_3d, K, R, camera_T1)
        M2_baseline = project_point_linear(points_3d, K, R, camera_T2)

        #uncertaintry estimation
        M_3d_baseline_uncertainty = monte_carlo_uncertainty(
            np.array([P1_baseline, P2_baseline]), 
            np.array([M1_baseline, M2_baseline]),
            points_3d,
            iterations=10000, noise_std=1)
        
        std_uncertainty_baseline_list.append(np.nanstd(M_3d_baseline_uncertainty, axis=0)[2])
        
    #extract the std of uncertainty
        std_uncertainty_contour = np.array([samp for samp in std_uncertainty_baseline_list])

        #convert to 2d array
    std_uncertainty_baseline = np.array(std_uncertainty_contour).reshape(len(baseline_list), -1)
    
    return std_uncertainty_baseline

        
        



#test the functions
def test_implementation():
    
    b = 0.5
    # Define intrinsic matrix K, rotation R, and translation T
    fov = np.deg2rad(60)
    width, height = 1920,1080
    focal_length = width / (2 * np.tan(fov/2))
    K = np.array([[focal_length, 0, width/2], 
                  [0, focal_length, height/2], 
                  [0, 0, 1]], dtype=np.float32)    
    #rotation matrix
    R = np.eye(3, dtype=np.float32)
    #camera position binocular case
    T1_binocular = np.array([0.5, 0, 0], dtype=np.float32)
    T2_binocular = np.array([-0.5, 0, 0], dtype=np.float32)
    #build projection matrices for each camera
    P1_binocular = K @ np.hstack((R, -R @ T1_binocular.reshape(3, 1)))
    P2_binocular = K @ np.hstack((R, -R @ T2_binocular.reshape(3, 1)))
     # generate 3d points in world coordinates
    X, Y = 0.0, 0.0
    Z_depth = np.linspace(0, 10, 100)  # 100 points
    points_3d = np.array([[X, Y, Z] for Z in Z_depth], dtype=np.float32)
    #project points to 2d (image plane)
    M1_binocular = project_point_linear(points_3d, K, R, T1_binocular)
    M2_binocular = project_point_linear(points_3d, K, R, T2_binocular)
    #triangulate points using by running several iterations
    M_3d_binocular_uncertainty = monte_carlo_uncertainty(
        np.array([P1_binocular, P2_binocular]), np.array([M1_binocular, M2_binocular]), points_3d,
        iterations=10000, noise_std=1)
    
    

    #set up linear camera set up
    T1_tri_camera_1 = np.array([0.5, 0, 0], dtype=np.float32)
    T2_tri_camera_2 = np.array([0, 0, 0], dtype=np.float32)
    T3_tri_camera_3 = np.array([-0.5, 0, 0], dtype=np.float32)
    
    #projection matrices for each camera
    P1_tri = K @ np.hstack((R, -R @ T1_tri_camera_1.reshape(3, 1)))
    P2_tri = K @ np.hstack((R, -R @ T2_tri_camera_2.reshape(3, 1)))
    P3_tri = K @ np.hstack((R, -R @ T3_tri_camera_3.reshape(3, 1)))
    
    #project pints to 2d image plane
    M1_tri = project_point_linear(points_3d, K, R, T1_tri_camera_1)
    M2_tri = project_point_linear(points_3d, K, R, T2_tri_camera_2)
    M3_tri = project_point_linear(points_3d, K, R, T3_tri_camera_3)
    
    #triangulate points using svd
    M_3d_tri_uncertainty = monte_carlo_uncertainty(
        np.array([P1_tri, P2_tri, P3_tri]), np.array([M1_tri, M2_tri, M3_tri]), points_3d,
        iterations=10000, noise_std=1)
    
    #triangular setup in the paper
    T1_triangular = np.array([-b, (-b * np.sqrt(3)/6), 0], dtype=np.float32)
    T2_triangular = np.array([0, (b * np.sqrt(3)/6 * 2), 0], dtype=np.float32)
    T3_triangular = np.array([b, (b * np.sqrt(3)/6), 0], dtype=np.float32)
    
    #projection matrices for each camera
    P1_triangular = K @ np.hstack((R, -R @ T1_triangular.reshape(3, 1)))
    P2_triangular = K @ np.hstack((R, -R @ T2_triangular.reshape(3, 1)))
    P3_triangular = K @ np.hstack((R, -R @ T3_triangular.reshape(3, 1)))
    
    #project points to 2d image plane
    M1_triangular = project_point_linear(points_3d, K, R, T1_triangular)
    M2_triangular = project_point_linear(points_3d, K, R, T2_triangular)
    M3_triangular = project_point_linear(points_3d, K, R, T3_triangular)
    
    #triangulate points using svd
    M_3d_triangular_uncertainty = monte_carlo_uncertainty(
        np.array([P1_triangular, P2_triangular, P3_triangular]), np.array([M1_triangular, M2_triangular, M3_triangular]), points_3d,
        iterations=10000, noise_std=1)
    

    #equilateral baseline set up
    #test points on equilateral triangle

    
    #projection matrices for the camera
    T1_equilateral = np.array([-b, 0, 0], dtype=np.float32)
    T2_equilateral = np.array([b, 0, 0], dtype=np.float32)
    T3_equilateral = np.array([0, 2*b*np.sqrt(3)/2, 0], dtype=np.float32)
    
    #build projection matrices
    P1_equilateral = K @ np.hstack((R, -R @ T1_equilateral.reshape(3, 1)))
    P2_equilateral = K @ np.hstack((R, -R @ T2_equilateral.reshape(3, 1)))
    P3_equilateral = K @ np.hstack((R, -R @ T3_equilateral.reshape(3, 1)))
    
    #project points to 2d image plane
    M1_equilateral = project_point_linear(points_3d, K, R, T1_equilateral)
    M2_equilateral = project_point_linear(points_3d, K, R, T2_equilateral)
    M3_equilateral = project_point_linear(points_3d, K, R, T3_equilateral)
    
    # perform 3df triangulation using svd
    M_3d_equilateral_uncertainty = monte_carlo_uncertainty(
        np.array([P1_equilateral, P2_equilateral, P3_equilateral]), 
        np.array([M1_equilateral, M2_equilateral, M3_equilateral]), 
        points_3d,
        iterations=10000, noise_std=1)
    
    linear_improvement = performance_improvement(
        np.nanstd(M_3d_binocular_uncertainty, axis=0)[2], 
        np.nanstd(M_3d_tri_uncertainty, axis=0)[2])
    
    
    
    print(f"Performance improvement linear camera setup: {linear_improvement:.2f}%")
    
    triangular_improvment = performance_improvement(
        np.nanstd(M_3d_binocular_uncertainty, axis=0)[2], 
        np.nanstd(M_3d_triangular_uncertainty, axis=0)[2])
    
    print(f"Performance improvement triangular camera setup in paper: {triangular_improvment:.2f}%")
    
    equilater_improvement = performance_improvement(
        np.nanstd(M_3d_binocular_uncertainty, axis=0)[2], 
        np.nanstd(M_3d_equilateral_uncertainty, axis=0)[2]) 
    
    print(f"Performance improvement equilateral camera setup: {equilater_improvement:.2f}%")


    #perfomance evaluation of the uncertainties due to measurement angle
    rho = np.linspace(0.5, 100, 100)
    angle_error = [ 0.05, 0.4, 0.5]
    
    #std uncertainty for varying baseline
    #std_uncertainty_baseline = varying_baseline(my_baseline_list, R, K, points_3d)
    
    #wish to plot contour plot of the uncertainty witrh varying baseline
    #create a meshgrid for the contour plot
    #B, Z = np.meshgrid(my_baseline_list, np.linspace(0, 10, 100))
    

    plt.figure()
    plt.subplot(1, 2, 1)
    plt.title("Uncertainty in 3D point triangulation")
    plt.xlabel("Depth (m)")
    plt.ylabel("Uncertainty (m)")
    plt.plot(np.linspace(0, 10, 100), M_3d_binocular_uncertainty[:,2], label='Depth uncertainty binocular case')
    plt.plot(np.linspace(0, 10, 100), M_3d_tri_uncertainty[:,2], label='Depth uncertainty linear camera - 3 cameras')
    plt.plot(np.linspace(0, 10, 100), M_3d_triangular_uncertainty[:,2], label='Depth uncertainty triangular isosceles arrangement')
    plt.plot(np.linspace(0, 10, 100), M_3d_equilateral_uncertainty[:,2], label='Depth uncertainty equilateral arrangement')
    plt.legend()    
    plt.grid(True)
    
    #plt.subplot(1, 2, 2)
    #for angle in angle_error:
        #uncertainty_2 = relative_dist_error(rho, angle)
        #uncertainty_n = relative_dist_error_n(rho, angle, 3)
        #plt.plot(rho, uncertainty_2, label=f"Angle error: {angle} rad")
        #plt.plot(rho, uncertainty_n, label=f"Angle error: {angle} rad with N={3}")
        
    #plt.title("Relative distance error vs depth ratio (ρ)")
    #plt.xlabel("Depth ratio (ρ)")
    #plt.ylabel("Relative distance error")
    #plt.legend()
    #plt.grid(True)

    
    
    
    
    plt.tight_layout()
    plt.show()
    
 

    
    
    
    
if __name__ == "__main__":
    test_implementation()
    # Run the test implementation
    