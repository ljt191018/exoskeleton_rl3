"""
2D Human-Exoskeleton-Musculoskeletal Simulation Environment.

Implements a simplified but physically grounded bipedal walking simulation with:
- 7 body segments (torso, 2x thigh, 2x shank, 2x foot)
- 9 DoFs (pelvis tx/ty/rot + 2x hip/knee/ankle)
- 18 Hill-type muscles (9 per leg)
- Exoskeleton providing assistive joint torques
- Ground contact model

Physics:
- Forward dynamics using articulated body algorithm (simplified)
- Muscle dynamics: F = activation * F_max * f_l(l) * f_v(v) + F_passive
- Ground reaction: spring-damper contact model
"""

import numpy as np
from config import (
    NUM_DOFS, NUM_MUSCLES, NUM_MUSCLE_RELATED_DOFS,
    NUM_HUMAN_STATES, NUM_HUMAN_ACTIONS, NUM_EXO_STATES, NUM_EXO_ACTIONS,
    SIM_DT, CONTROL_DT, GRAVITY,
    SEGMENT_MASS, SEGMENT_LENGTH,
    MUSCLE_MAX_FORCE, TENDON_SLACK_LENGTH, OPTIMAL_FIBER_LENGTH,
    REWARD_TRACKING_WEIGHT, REWARD_STABILITY_WEIGHT,
    REWARD_EFFORT_WEIGHT, REWARD_SURVIVAL_WEIGHT,
    MAX_EPISODE_LENGTH, JOINT_LIMITS
)

# ==============================================================================
# Muscle Model
# ==============================================================================
class Muscle:
    """
    Simplified Hill-type muscle model.
    
    Force components:
    - Active force: activation * F_max * f_l(l_ce) * f_v(v_ce)
    - Passive force: exponential function of length
    
    Moment arm is approximated as constant per muscle-joint pair.
    """
    def __init__(self, name, f_max, l_opt, l_tendon, moment_arms):
        """
        Args:
            name: Muscle identifier
            f_max: Maximum isometric force (N)
            l_opt: Optimal fiber length (m)
            l_tendon: Tendon slack length (m)
            moment_arms: dict {joint_idx: moment_arm_value} (m)
        """
        self.name = name
        self.f_max = f_max
        self.l_opt = l_opt
        self.l_tendon = l_tendon
        self.moment_arms = moment_arms  # {joint_idx: r}
        self.activation = 0.0
    
    def compute_force(self, joint_angles, joint_velocities):
        """
        Compute muscle force and resulting joint torques.
        
        Args:
            joint_angles: Current joint angles (rad)
            joint_velocities: Current joint velocities (rad/s)
            
        Returns:
            tuple: (force, torques_dict)
                force: Scalar muscle force (N)
                torques_dict: {joint_idx: torque}
        """
        # Simplified muscle length: sum of moment arms * joint angles + tendon length
        l_ce = self.l_tendon
        v_ce = 0.0
        
        for j_idx, r in self.moment_arms.items():
            l_ce += r * joint_angles[j_idx]
            v_ce += r * joint_velocities[j_idx]
        
        # Normalize fiber length
        l_norm = np.clip(l_ce / self.l_opt, 0.5, 1.5)
        
        # Force-length relationship (simplified Gaussian)
        fl = np.exp(-((l_norm - 1.0) ** 2) / 0.45)
        
        # Force-velocity relationship (simplified)
        v_norm = v_ce / (10.0 * self.l_opt)  # Normalize by max contraction velocity
        if v_norm < 0:  # Concentric
            fv = (1.0 + v_norm) / (1.0 - 3.0 * v_norm)
        else:  # Eccentric
            fv = (1.0 + 1.5 * v_norm) / (1.0 + v_norm)
        fv = np.clip(fv, 0.1, 1.5)
        
        # Passive force (exponential)
        fp = 0.0
        if l_norm > 1.0:
            fp = 0.5 * (np.exp(5.0 * (l_norm - 1.0)) - 1.0) / (np.exp(3.0) - 1.0)
        
        # Total force
        force = self.activation * self.f_max * fl * fv + self.f_max * fp
        
        # Compute joint torques: tau = -r * F (for each joint spanned)
        torques = {}
        for j_idx, r in self.moment_arms.items():
            torques[j_idx] = -r * force
        
        return force, torques


# ==============================================================================
# Ground Contact Model
# ==============================================================================
class GroundContact:
    """Spring-damper ground contact model."""
    
    def __init__(self, stiffness=20000.0, damping=1000.0, friction=0.8):
        self.stiffness = stiffness  # N/m
        self.damping = damping      # Ns/m
        self.friction = friction    # Coulomb friction coefficient
    
    def compute_force(self, foot_pos, foot_vel):
        """
        Compute ground reaction force.
        
        Args:
            foot_pos: [x, y] position of foot
            foot_vel: [vx, vy] velocity of foot
            
        Returns:
            np.ndarray: [fx, fy] ground reaction force
        """
        if foot_pos[1] > 0:  # Above ground
            return np.array([0.0, 0.0])
        
        # Vertical force (spring-damper)
        fy = -self.stiffness * foot_pos[1] - self.damping * foot_vel[1]
        fy = max(0.0, fy)  # No suction
        
        # Horizontal friction force
        fx = -self.damping * foot_vel[0]
        fx = np.clip(fx, -self.friction * fy, self.friction * fy)
        
        return np.array([fx, fy])


# ==============================================================================
# Human-Exoskeleton Environment
# ==============================================================================
class Environment:
    """
    2D Bipedal walking environment with human, exoskeleton, and muscles.
    
    State consists of generalized coordinates (positions, velocities) and
    task-related variables (target speed, phase, etc.).
    
    Actions are joint torques for human and exoskeleton; muscle activations
    are computed by MuscleNN to realize the human's desired torques.
    """
    
    def __init__(self, target_speed=1.0, seed=None):
        """
        Args:
            target_speed: Desired forward walking speed (m/s)
            seed: Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)
        
        self.target_speed = target_speed
        self.dt = CONTROL_DT
        self.sim_dt = SIM_DT
        self.num_substeps = int(CONTROL_DT / SIM_DT)
        
        # Degrees of freedom
        # 0: pelvis_x, 1: pelvis_y, 2: pelvis_rot
        # 3: left_hip, 4: left_knee, 5: left_ankle
        # 6: right_hip, 7: right_knee, 8: right_ankle
        self.num_dofs = NUM_DOFS
        self.num_muscles = NUM_MUSCLES
        self.num_muscle_related_dofs = NUM_MUSCLE_RELATED_DOFS
        
        # Body segments: torso(0), l_thigh(1), l_shank(2), l_foot(3),
        #                r_thigh(4), r_shank(5), r_foot(6)
        self.segment_masses = SEGMENT_MASS.copy()
        self.segment_lengths = SEGMENT_LENGTH.copy()
        self.total_mass = np.sum(self.segment_masses)
        
        # Ground contact
        self.ground = GroundContact()
        
        # Initialize muscles
        self._init_muscles()
        
        # Joint PD controllers (intrinsic muscle-reflex-like, for stability)
        self.kp_human = np.array([0, 0, 100, 80, 60, 40, 80, 60, 40], dtype=np.float32)
        self.kd_human = np.array([0, 0, 10, 8, 6, 4, 8, 6, 4], dtype=np.float32)
        
        # Episode tracking
        self.step_count = 0
        self.total_distance = 0.0
        self.prev_pelvis_x = 0.0
        
        # Exoskeleton assistance state
        self.exo_torque = np.zeros(self.num_dofs, dtype=np.float32)
        self.battery_level = 1.0
        
        # Initialize state
        self.reset()
    
    def _init_muscles(self):
        """Initialize 18 muscles (9 per leg)."""
        self.muscles = []
        
        # Left leg muscles
        left_muscles = [
            # Name, F_max, l_opt, l_tendon, {joint_idx: moment_arm}
            ('l_iliopsoas', 1500, 0.1, 0.15, {3: 0.04}),      # Hip flexor
            ('l_gluteus', 1500, 0.11, 0.1, {3: -0.04}),       # Hip extensor
            ('l_hamstring', 1000, 0.12, 0.12, {3: -0.03, 4: -0.03}),  # Bi-articular
            ('l_rectus_femoris', 1000, 0.1, 0.12, {3: 0.03, 4: 0.03}),  # Bi-articular
            ('l_vastus', 2000, 0.1, 0.15, {4: 0.04}),         # Knee extensor
            ('l_gastrocnemius', 1500, 0.09, 0.2, {4: -0.03, 5: 0.04}),  # Knee flex/ankle ext
            ('l_soleus', 2000, 0.08, 0.22, {5: 0.04}),        # Ankle extensor
            ('l_tibialis_anterior', 800, 0.1, 0.18, {5: -0.03}),  # Ankle flexor
            ('l_adductor', 1000, 0.1, 0.1, {3: 0.02}),        # Hip adductor
        ]
        
        # Right leg muscles (mirror of left)
        right_muscles = [
            ('r_iliopsoas', 1500, 0.1, 0.15, {6: 0.04}),
            ('r_gluteus', 1500, 0.11, 0.1, {6: -0.04}),
            ('r_hamstring', 1000, 0.12, 0.12, {6: -0.03, 7: -0.03}),
            ('r_rectus_femoris', 1000, 0.1, 0.12, {6: 0.03, 7: 0.03}),
            ('r_vastus', 2000, 0.1, 0.15, {7: 0.04}),
            ('r_gastrocnemius', 1500, 0.09, 0.2, {7: -0.03, 8: 0.04}),
            ('r_soleus', 2000, 0.08, 0.22, {8: 0.04}),
            ('r_tibialis_anterior', 800, 0.1, 0.18, {8: -0.03}),
            ('r_adductor', 1000, 0.1, 0.1, {6: 0.02}),
        ]
        
        for params in left_muscles + right_muscles:
            name, fmax, lopt, ltend, ma = params
            self.muscles.append(Muscle(name, fmax, lopt, ltend, ma))
    
    def reset(self):
        """
        Reset the simulation to initial standing pose.
        
        Returns:
            dict: Initial observations for human and exoskeleton
        """
        # Generalized coordinates: [positions(9), velocities(9)]
        self.q = np.zeros(self.num_dofs, dtype=np.float32)
        self.qd = np.zeros(self.num_dofs, dtype=np.float32)
        self.qdd = np.zeros(self.num_dofs, dtype=np.float32)
        
        # Initial standing pose
        self.q[1] = 1.0  # pelvis height ~1m
        self.q[2] = 0.0  # upright torso
        # Slight bend in knees
        self.q[4] = 0.3   # left knee
        self.q[7] = 0.3   # right knee
        
        self.qd[:] = 0.0
        self.qdd[:] = 0.0
        
        # Reset muscles
        for m in self.muscles:
            m.activation = 0.0
        
        # Reset episode tracking
        self.step_count = 0
        self.total_distance = 0.0
        self.prev_pelvis_x = self.q[0]
        self.exo_torque = np.zeros(self.num_dofs, dtype=np.float32)
        self.battery_level = 1.0
        
        # Compute initial muscle torques
        self._update_muscle_torques()
        
        return self.get_observations()
    
    def _update_muscle_torques(self):
        """Compute joint torques produced by muscles."""
        self.muscle_torque = np.zeros(self.num_dofs, dtype=np.float32)
        
        for muscle in self.muscles:
            force, torques = muscle.compute_force(self.q, self.qd)
            for j_idx, tau in torques.items():
                self.muscle_torque[j_idx] += tau
    
    def get_observations(self):
        """
        Get current observations for both human and exoskeleton.
        
        Returns:
            dict: {'human': human_obs, 'exo': exo_obs}
        """
        human_obs = self._get_human_observation()
        exo_obs = self._get_exo_observation()
        return {'human': human_obs, 'exo': exo_obs}
    
    def _get_human_observation(self):
        """
        Construct human observation vector.
        
        Features:
        - Joint angles (9)
        - Joint velocities (9)
        - COM position (2)
        - COM velocity (2)
        - Foot contact flags (2)
        - Target velocity (1)
        - Gait phase (1) ≈ sin(2*pi*step/period)
        """
        obs = np.zeros(NUM_HUMAN_STATES, dtype=np.float32)
        
        # Joint angles (normalized)
        obs[0:9] = self.q[:]
        obs[1] -= 1.0  # Normalize pelvis height around 1m
        
        # Joint velocities
        obs[9:18] = self.qd[:]
        
        # COM position (approximated as pelvis position)
        obs[18] = self.q[0]  # x
        obs[19] = self.q[1]  # y
        
        # COM velocity
        obs[20] = self.qd[0]
        obs[21] = self.qd[1]
        
        # Foot contact flags
        l_foot_pos = self._get_foot_position('left')
        r_foot_pos = self._get_foot_position('right')
        obs[22] = 1.0 if l_foot_pos[1] <= 0.01 else 0.0
        obs[23] = 1.0 if r_foot_pos[1] <= 0.01 else 0.0
        
        # Target velocity
        obs[24] = self.target_speed
        
        # Gait phase (sinusoidal)
        obs[25] = np.sin(2 * np.pi * self.step_count / 100)
        
        return obs
    
    def _get_exo_observation(self):
        """
        Construct exoskeleton observation vector.
        
        Features:
        - Joint angles (9)
        - Joint velocities (9)
        - Human-exoskeleton interaction forces (6) [simplified]
        - Battery level (1)
        - Assistance mode indicator (1)
        - Human intent estimation (3)
        """
        obs = np.zeros(NUM_EXO_STATES, dtype=np.float32)
        
        # Joint angles
        obs[0:9] = self.q[:]
        obs[1] -= 1.0
        
        # Joint velocities
        obs[9:18] = self.qd[:]
        
        # Interaction forces (human torque + exo torque as proxy)
        obs[18:24] = self.muscle_torque[3:9] / 100.0  # Normalized
        
        # Battery level
        obs[24] = self.battery_level
        
        # Assistance mode
        obs[25] = 1.0  # Always active for now
        
        # Human intent (desired speed, torso angle, step frequency)
        obs[26] = self.target_speed
        obs[27] = self.q[2]  # torso angle
        obs[28] = self.qd[0]  # forward velocity
        
        return obs
    
    def _get_foot_position(self, side):
        """Compute foot position in world frame."""
        if side == 'left':
            hip_idx = 3
            knee_idx = 4
            ankle_idx = 5
            thigh_len = self.segment_lengths[1]
            shank_len = self.segment_lengths[2]
        else:
            hip_idx = 6
            knee_idx = 7
            ankle_idx = 8
            thigh_len = self.segment_lengths[4]
            shank_len = self.segment_lengths[5]
        
        # Simple forward kinematics for leg
        pelvis_x, pelvis_y = self.q[0], self.q[1]
        pelvis_rot = self.q[2]
        
        # Hip position
        hip_angle = self.q[hip_idx]
        hip_x = pelvis_x + 0.1 * np.cos(pelvis_rot) * (-1 if side == 'left' else 1)
        hip_y = pelvis_y - 0.1 * np.sin(pelvis_rot)
        
        # Knee position
        knee_angle = hip_angle - self.q[knee_idx]  # Relative angle
        knee_x = hip_x + thigh_len * np.sin(hip_angle)
        knee_y = hip_y - thigh_len * np.cos(hip_angle)
        
        # Ankle/Foot position
        ankle_angle = knee_angle - self.q[ankle_idx]
        foot_x = knee_x + shank_len * np.sin(knee_angle)
        foot_y = knee_y - shank_len * np.cos(knee_angle)
        
        return np.array([foot_x, foot_y])
    
    def get_muscle_tuples(self):
        """
        Get training data for MuscleNN.
        
        Returns:
            list of tuples: (JtA, tau_des, L, b) for each muscle
                JtA: Jacobian transpose * activation (for this muscle)
                tau_des: Desired joint torque
                L: Moment arm matrix row
                b: Passive force contribution
        """
        muscle_tuples = []
        
        for i, muscle in enumerate(self.muscles):
            # JtA: muscle's contribution to torque (simplified)
            jta = np.zeros(self.num_muscle_related_dofs, dtype=np.float32)
            
            # L: moment arm row vector
            l_vec = np.zeros((self.num_dofs, 1), dtype=np.float32)
            
            # b: passive force contribution
            b_vec = np.zeros(self.num_dofs, dtype=np.float32)
            
            # Fill in moment arms
            for j_idx, r in muscle.moment_arms.items():
                l_vec[j_idx, 0] = r
                
                # Map to muscle-related DoF index (simplified mapping)
                if j_idx < self.num_muscle_related_dofs:
                    jta[j_idx] = r * muscle.activation
            
            # Compute passive contribution
            _, torques = muscle.compute_force(self.q, self.qd)
            passive_torques = {}
            
            # Recompute with zero activation for passive force
            orig_act = muscle.activation
            muscle.activation = 0.0
            _, passive_torques = muscle.compute_force(self.q, self.qd)
            muscle.activation = orig_act
            
            for j_idx, tau in passive_torques.items():
                b_vec[j_idx] = tau
            
            tau_des = self.desired_torque if hasattr(self, 'desired_torque') else np.zeros(self.num_dofs)
            
            muscle_tuples.append((jta, tau_des, l_vec, b_vec))
        
        return muscle_tuples
    
    def set_human_actions(self, actions):
        """
        Set human actions (desired joint torques).
        
        Args:
            actions: np.ndarray of shape (NUM_HUMAN_ACTIONS,) containing desired torques
        """
        self.human_desired_torque = actions.astype(np.float32)
        self.desired_torque = self.human_desired_torque.copy()
    
    def set_exo_actions(self, actions):
        """
        Set exoskeleton actions (assistive torques).
        
        Args:
            actions: np.ndarray of shape (NUM_EXO_ACTIONS,) containing assistive torques
        """
        self.exo_torque = actions.astype(np.float32) * 50.0  # Scale to reasonable torque range
        
        # Reduce battery proportionally to exoskeleton effort
        exo_effort = np.sum(np.abs(self.exo_torque))
        self.battery_level = max(0.0, self.battery_level - exo_effort * 1e-5)
    
    def set_activation_levels(self, activations):
        """
        Set muscle activation levels.
        
        Args:
            activations: np.ndarray of shape (NUM_MUSCLES,) in [0, 1]
        """
        activations = np.clip(activations, 0.0, 1.0)
        for i, muscle in enumerate(self.muscles):
            muscle.activation = float(activations[i])
        
        # Update muscle torques
        self._update_muscle_torques()
    
    def get_muscle_torques(self):
        """
        Return current muscle-generated joint torques.
        
        Returns:
            np.ndarray: Joint torques from muscles, shape (NUM_DOFS,)
        """
        return self.muscle_torque.copy()
    
    def get_desired_torques_human(self):
        """
        Return human's desired joint torques.
        
        Returns:
            np.ndarray: Desired torques, shape (NUM_DOFS,)
        """
        if not hasattr(self, 'desired_torque'):
            return np.zeros(self.num_dofs, dtype=np.float32)
        return self.desired_torque.copy()
    
    def steps(self):
        """
        Perform one control step of simulation (integrate physics).
        Substeps SIM_DT for numerical stability.
        
        Returns:
            dict: {'exo_reward': float, 'human_reward': float, 'done': bool}
        """
        for _ in range(self.num_substeps):
            self._simulation_step()
        
        self.step_count += 1
        
        # Compute rewards
        exo_reward, human_reward = self._compute_rewards()
        
        # Check termination
        done = self._check_termination()
        
        return {
            'exo_reward': exo_reward,
            'human_reward': human_reward,
            'done': done
        }
    
    def _simulation_step(self):
        """Single physics integration step using semi-implicit Euler."""
        # === Forward Dynamics ===
        # Compute total torque at each joint
        total_torque = self.muscle_torque.copy()
        
        # Add human PD-like contribution
        if hasattr(self, 'human_desired_torque'):
            pd_torque = self.kp_human * (self.human_desired_torque - self.qd) - self.kd_human * self.qdd
            total_torque += pd_torque * 0.1  # Small PD contribution
        
        # Add exoskeleton assistance
        total_torque += self.exo_torque
        
        # Add gravity compensation (simplified)
        gravity_torque = np.zeros(self.num_dofs)
        gravity_torque[1] = -self.total_mass * 9.81  # vertical gravity on pelvis
        
        # Simplified mass matrix (diagonal approximation)
        mass_diag = np.ones(self.num_dofs, dtype=np.float32)
        mass_diag[0] = self.total_mass  # pelvis x
        mass_diag[1] = self.total_mass  # pelvis y
        mass_diag[2] = 5.0  # pelvis rotation
        for i in range(3, 9):
            mass_diag[i] = 2.0  # limb joints
        
        # Compute accelerations: qdd = M^{-1} * (tau + tau_gravity - C)
        # Simplified: ignore Coriolis for stability
        self.qdd = (total_torque + gravity_torque) / mass_diag
        
        # Add small damping
        damping = -0.1 * self.qd
        self.qdd += damping
        
        # === Ground Contact Forces ===
        l_foot_pos = self._get_foot_position('left')
        r_foot_pos = self._get_foot_position('right')
        
        l_foot_vel = np.array([self.qd[0], self.qd[1]])  # Simplified
        r_foot_vel = np.array([self.qd[0], self.qd[1]])
        
        l_grf = self.ground.compute_force(l_foot_pos, l_foot_vel)
        r_grf = self.ground.compute_force(r_foot_pos, r_foot_vel)
        
        # Apply ground reaction to pelvis (simplified)
        total_grf = l_grf + r_grf
        self.qdd[0] += total_grf[0] / self.total_mass
        self.qdd[1] += total_grf[1] / self.total_mass
        
        # === Integration ===
        self.qd += self.qdd * self.sim_dt
        self.q += self.qd * self.sim_dt
        
        # === Joint Limits ===
        # Enforce joint limits with soft constraint
        for i in range(3, 9):
            joint_name = ['hip', 'knee', 'ankle'][(i - 3) % 3]
            low, high = JOINT_LIMITS[joint_name]
            if self.q[i] < low:
                self.q[i] = low
                self.qd[i] = max(0, self.qd[i])  # Stop motion toward limit
            elif self.q[i] > high:
                self.q[i] = high
                self.qd[i] = min(0, self.qd[i])
    
    def _compute_rewards(self):
        """
        Compute rewards for exoskeleton and human.
        
        Human reward: velocity tracking + postural stability + survival
        Exo reward: assist human + energy efficiency + survival
        """
        # Current forward velocity
        forward_vel = self.qd[0]
        
        # Velocity tracking error
        vel_error = abs(forward_vel - self.target_speed)
        vel_reward = np.exp(-2.0 * vel_error)
        
        # Postural stability (upright torso, appropriate height)
        torso_reward = np.exp(-5.0 * self.q[2] ** 2)  # Penalize torso rotation
        height_reward = np.exp(-5.0 * (self.q[1] - 1.0) ** 2)
        
        # Energy penalty
        muscle_effort = np.sum([m.activation ** 2 for m in self.muscles])
        exo_effort = np.sum(self.exo_torque ** 2)
        
        # === Human Reward ===
        human_reward = (
            REWARD_TRACKING_WEIGHT * vel_reward +
            REWARD_STABILITY_WEIGHT * (torso_reward + height_reward) * 0.5 +
            REWARD_SURVIVAL_WEIGHT * 0.01 +
            REWARD_EFFORT_WEIGHT * (-muscle_effort)
        )
        
        # === Exoskeleton Reward ===
        # Exo should assist human while being energy efficient
        assistance_quality = vel_reward * torso_reward
        battery_penalty = 0.0 if self.battery_level > 0.1 else -1.0
        
        exo_reward = (
            REWARD_TRACKING_WEIGHT * assistance_quality +
            REWARD_SURVIVAL_WEIGHT * 0.01 +
            REWARD_EFFORT_WEIGHT * (-exo_effort) * 0.1 +
            0.5 * battery_penalty
        )
        
        return float(exo_reward), float(human_reward)
    
    def _check_termination(self):
        """Check if episode should terminate."""
        # Fall: pelvis too low
        if self.q[1] < 0.5:
            return True
        
        # Fall: torso too tilted
        if abs(self.q[2]) > 0.8:
            return True
        
        # Out of bounds
        if abs(self.q[0]) > 50.0:
            return True
        
        # Max episode length
        if self.step_count >= MAX_EPISODE_LENGTH:
            return True
        
        return False
    
    def get_exo_reward(self):
        """Return exoskeleton reward for current step (call after steps())."""
        exo_r, _ = self._compute_rewards()
        return exo_r
    
    def get_human_reward(self):
        """Return human reward for current step (call after steps())."""
        _, human_r = self._compute_rewards()
        return human_r
    
    def is_end_of_episode(self):
        """Check if current episode has ended."""
        return self._check_termination()
