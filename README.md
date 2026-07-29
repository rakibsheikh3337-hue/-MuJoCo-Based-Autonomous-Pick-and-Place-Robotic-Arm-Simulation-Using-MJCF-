# Autonomous Pick-and-Place Robotic Manipulator using MuJoCo

## Project Overview

This project presents the design and implementation of an autonomous robotic manipulation system using the MuJoCo physics engine and a Python-based control framework. The system performs autonomous pick-and-place operations within a simulated environment using a 4-DOF serial robotic manipulator equipped with a parallel two-finger gripper.

The robotic manipulator is modeled using the MuJoCo XML (MJCF) framework, while the controller is implemented in Python. The controller integrates inverse kinematics, Proportional-Derivative (PD) joint control, gripper control, and autonomous task sequencing to perform complete object manipulation without human intervention.

---

## Features

- 4-DOF Serial Robotic Manipulator
- MuJoCo Physics-Based Simulation
- MJCF Robot Modeling
- Python-Based Robot Controller
- Inverse Kinematics (IK)
- Proportional-Derivative (PD) Joint Controller
- Parallel Two-Finger Gripper
- Autonomous Pick-and-Place Algorithm
- Structured Simulation Workspace
- Sequential Object Manipulation

---

## Project Structure

```
Project/
│
├── models/
│   └── so101_horizontal.xml
│
├── scripts/
│   └── run_so101_horizontal_cycle.py
│
├── dataset/
│   └── proprioceptive_dataset.csv
│
├── report/
│   └── project_report.pdf
│
├── screenshots/
│   ├── workspace.png
│   ├── robot.png
│   ├── grasp.png
│   ├── transport.png
│   └── placement.png
|── video/
|   ├── demo video.mp4
|
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Software Requirements

- Python 3.10 or later
- MuJoCo
- NumPy
- mujoco Python API

---

## Installation

Clone the repository

```bash
git clone https://github.com/yourusername/robotic-pick-place.git
```

Move into the project directory

```bash
cd robotic-pick-place
```

Install the required Python packages

```bash
pip install -r requirements.txt
```

---

## Running the Project

Execute the controller

```bash
python run_so101_horizontal_cycle.py
```

The MuJoCo simulator will open automatically and execute the autonomous pick-and-place sequence.

---

## System Workflow

1. Load the MJCF robot model.
2. Initialize the MuJoCo simulation.
3. Detect the predefined target object.
4. Compute inverse kinematics.
5. Apply PD joint control.
6. Move the robotic arm.
7. Close the gripper.
8. Lift the object.
9. Transport to the target container.
10. Release the object.
11. Repeat for remaining objects.
12. Finish the simulation.

---

## Robot Specifications

| Parameter | Description |
|------------|-------------|
| Robot Type | Serial Manipulator |
| Degrees of Freedom | 4 |
| End-Effector | Parallel Two-Finger Gripper |
| Simulation Engine | MuJoCo |
| Robot Model | MJCF |
| Controller | Python |
| Control Method | PD Control |
| Motion Planning | Inverse Kinematics |

---

## Results

The developed robotic system successfully performs autonomous pick-and-place operations within the MuJoCo simulation environment.

The system demonstrates:

- Stable robot motion
- Accurate object grasping
- Smooth trajectory execution
- Reliable object transportation
- Successful object placement
- Continuous autonomous operation

---

## Future Improvements

Possible future extensions include:

- Computer Vision Integration
- YOLO-Based Object Detection
- Real Hardware Implementation
- ROS2 Integration
- Reinforcement Learning
- Adaptive Motion Planning
- Obstacle Avoidance
- Multi-Robot Coordination
- Force/Torque Sensor Integration

---

## Technologies Used

- MuJoCo
- MJCF
- Python
- NumPy
- Robotics
- Inverse Kinematics
- PD Controller

---

## Author

**Rakib Sheikh**

Bachelor of Science (B.Sc.)
Robotics and Automation Engineering (RAE)

---

## Acknowledgements

This project was completed as part of the Advanced Robotics Laboratory course. The project utilizes the MuJoCo Physics Engine and Python for developing and evaluating an autonomous robotic manipulation system.

---

## License

This project is developed for educational and research purposes.
