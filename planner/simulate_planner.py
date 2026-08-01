import matplotlib.pyplot as plt
import numpy as np
from safety_planner import SafetyPlanner

# Simulated car path (ego)
ego_x = np.linspace(0, 200, 50)
ego_y = np.zeros_like(ego_x)
ego_path = list(zip(ego_x, ego_y))

# Simulated pedestrian path (predicted by LSTM)
ped_x = np.linspace(120, 60, 10)
ped_y = np.linspace(0, 40, 10)
ped_future = list(zip(ped_x, ped_y))

planner = SafetyPlanner(safe_distance=20)

brake = planner.should_brake(ego_path, ped_future)

plt.plot(ego_x, ego_y, 'b-', label='Ego Path')
plt.plot(ped_x, ped_y, 'r--', label='Pedestrian Predicted Path')

for (x, y) in ped_future:
    circle = plt.Circle((x, y), 20, color='r', alpha=0.2)
    plt.gca().add_patch(circle)

plt.axis('equal')
plt.legend()
plt.title("🚗 Safety Planner Decision: " + ("BRAKE" if brake else "SAFE"))
plt.show()
