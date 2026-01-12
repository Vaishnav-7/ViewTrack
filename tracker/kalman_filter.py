import numpy as np
from scipy.linalg import block_diag

class KalmanFilter:
    """Kalman Filter for tracking bounding boxes in image space."""
    
    def __init__(self):
        ndim, dt = 4, 1.
        
        # State transition matrix
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
            
        # Observation matrix
        self._update_mat = np.eye(ndim, 2 * ndim)
        
        # Motion and observation uncertainty
        self._std_weight_position = 1. / 20
        self._std_weight_velocity = 1. / 160
        
    def initiate(self, measurement):
        """Create track from unassociated measurement.
        
        Args:
            measurement: Bounding box [x, y, a, h] where a=aspect ratio
        
        Returns:
            mean: Initial state (8D: position + velocity)
            covariance: Initial covariance matrix
        """
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]
        
        std = [
            2 * self._std_weight_position * measurement[3],
            2 * self._std_weight_position * measurement[3],
            1e-2,
            2 * self._std_weight_position * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            1e-5,
            10 * self._std_weight_velocity * measurement[3]
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance
    
    def predict(self, mean, covariance):
        """Run Kalman filter prediction step.
        
        Args:
            mean: Previous state mean (8D)
            covariance: Previous state covariance (8x8)
        
        Returns:
            Predicted mean and covariance
        """
        std_pos = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-2,
            self._std_weight_position * mean[3]
        ]
        std_vel = [
            self._std_weight_velocity * mean[3],
            self._std_weight_velocity * mean[3],
            1e-5,
            self._std_weight_velocity * mean[3]
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        
        mean = np.dot(self._motion_mat, mean)
        covariance = np.linalg.multi_dot((
            self._motion_mat, covariance, self._motion_mat.T)) + motion_cov
        
        return mean, covariance
    
    def update(self, mean, covariance, measurement):
        """Run Kalman filter correction step.
        
        Args:
            mean: Predicted state mean
            covariance: Predicted state covariance
            measurement: New measurement [x, y, a, h]
        
        Returns:
            Updated mean and covariance
        """
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-1,
            self._std_weight_position * mean[3]
        ]
        innovation_cov = np.diag(np.square(std))
        
        mean_proj = np.dot(self._update_mat, mean)
        covariance_proj = np.linalg.multi_dot((
            self._update_mat, covariance, self._update_mat.T))
        
        # Kalman gain
        chol_factor = np.linalg.cholesky(
            covariance_proj + innovation_cov)
        kalman_gain = np.linalg.multi_dot((
            covariance, self._update_mat.T,
            np.linalg.inv(chol_factor).T,
            np.linalg.inv(chol_factor)))
        
        # Innovation
        innovation = measurement - mean_proj
        
        new_mean = mean + np.dot(kalman_gain, innovation)
        new_covariance = covariance - np.linalg.multi_dot((
            kalman_gain, chol_factor, chol_factor.T, kalman_gain.T))
        
        return new_mean, new_covariance