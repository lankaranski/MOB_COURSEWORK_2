from geometry_msgs.msg import Pose, PoseArray, Quaternion, Point
from . pf_base import PFLocaliserBase

from . util import rotateQuaternion, getHeading
import math
import random
import numpy as np

class PFLocaliser(PFLocaliserBase):
       
    def __init__(self, logger, clock):
        # ----- Call the superclass constructor
        super().__init__(logger, clock)
        
        # ----- Set motion model parameters
        self.ODOM_ROTATION_NOISE = 0.5      # Odometry model rotation noise
        self.ODOM_TRANSLATION_NOISE = 0.1    # Odometry model x axis noise
        self.ODOM_DRIFT_NOISE = 0.5         # Odometry model y axis noise

        # ----- Sensor model parameters
        self.NUMBER_PREDICTED_READINGS = 20     # Number of readings to predict
        
       
    def initialise_particle_cloud(self, initialpose):
        """
        Set particle cloud to initialpose plus noise

        Called whenever an initialpose message is received (to change the
        starting location of the robot), or a new occupancy_map is received.
        self.particlecloud can be initialised here. Initial pose of the robot
        is also set here.
        
        :Args:
            | initialpose: the initial pose estimate
        :Return:
            | (geometry_msgs.msg.PoseArray) poses of the particles
        """
        num_particles = 200
        particle_cloud = PoseArray()
        
        # noise parameters for initialisation
        sigma_pos = 0.5  
        sigma_rot = 0.2  

        initial_x = initialpose.pose.pose.position.x
        initial_y = initialpose.pose.pose.position.y
        initial_orientation = initialpose.pose.pose.orientation
        initial_yaw = getHeading(initial_orientation)

        for _ in range(num_particles):
            pose = Pose()
            # added gaussian noise to position
            pose.position.x = initial_x + random.gauss(0, sigma_pos)
            pose.position.y = initial_y + random.gauss(0, sigma_pos)
            pose.position.z = 0.0
            
            # added gaussian noise to rotation
            noise_yaw = random.gauss(0, sigma_rot)
            pose.orientation = rotateQuaternion(initial_orientation, noise_yaw)
            
            particle_cloud.poses.append(pose)
            
        return particle_cloud

    
    def update_particle_cloud(self, scan):
        """
        This should use the supplied laser scan to update the current
        particle cloud. i.e. self.particlecloud should be updated.
        
        :Args:
            | scan (sensor_msgs.msg.LaserScan): laser scan to use for update
        """
        
        # calculate weights for all particles
        weights = []
        for pose in self.particlecloud.poses:
            weight = self.sensor_model.get_weight(scan, pose)
            weights.append(weight)
            
        # normalise weights
        total_weight = sum(weights)
        if total_weight > 0:
            weights = [w / total_weight for w in weights]
        else:
            # if all weights are zero, re-distribute uniformly
            weights = [1.0 / len(weights)] * len(weights)

        # resample particles based on weights
        new_particles = PoseArray()
        num_particles = len(self.particlecloud.poses)
        
        # simple roulette wheel selection
        cumulative_weights = np.cumsum(weights)
        
        # resampling
        for _ in range(num_particles):
            r = random.random()
            # find index where r falls in cumulative weights
            # this is O(N*N) effectively if simplified, but O(N log N) with binary search. 
            # given N=200, linear search is fine.
            
            # this selects a particle index based on the random value
            # since normalised cumulative_weights[-1] is 1.0, r is in [0, 1]
            
            index = np.searchsorted(cumulative_weights, r)
            
            # creates a copy of the selected particle
            selected_pose = self.particlecloud.poses[index]
            new_pose = Pose()
            
            # adds small noise to prevent particle depletion
            fuzz_pos = 0.05
            fuzz_rot = 0.02
            
            new_pose.position.x = selected_pose.position.x + random.gauss(0, fuzz_pos)
            new_pose.position.y = selected_pose.position.y + random.gauss(0, fuzz_pos)
            new_pose.position.z = 0.0
            new_pose.orientation = rotateQuaternion(selected_pose.orientation, random.gauss(0, fuzz_rot))
            
            new_particles.poses.append(new_pose)
            
        self.particlecloud = new_particles

    def estimate_pose(self):
        """
        This should calculate and return an updated robot pose estimate based
        on the particle cloud (self.particlecloud).
        
        Create new estimated pose, given particle cloud
        E.g. just average the location and orientation values of each of
        the particles and return this.
        
        Better approximations could be made by doing some simple clustering,
        e.g. taking the average location of half the particles after 
        throwing away any which are outliers

        :Return:
            | (geometry_msgs.msg.Pose) robot's estimated pose.
         """
        estimated_pose = Pose()
        
        if not self.particlecloud.poses:
            return estimated_pose

        # to calculate mean position
        mean_x = 0.0
        mean_y = 0.0
        
        # to calculate mean orientation using circular mean
        sin_sum = 0.0
        cos_sum = 0.0
        
        num_particles = len(self.particlecloud.poses)
        
        for pose in self.particlecloud.poses:
            mean_x += pose.position.x
            mean_y += pose.position.y
            
            yaw = getHeading(pose.orientation)
            sin_sum += math.sin(yaw)
            cos_sum += math.cos(yaw)
            
        estimated_pose.position.x = mean_x / num_particles
        estimated_pose.position.y = mean_y / num_particles
        estimated_pose.position.z = 0.0
        
        mean_yaw = math.atan2(sin_sum, cos_sum)
        estimated_pose.orientation = rotateQuaternion(Quaternion(w=1.0), mean_yaw)
        
        return estimated_pose
