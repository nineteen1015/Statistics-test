import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle, Circle
from heapq import heappush, heappop
from shapely.geometry import Polygon
import sys

# ==================== 全局配置 ====================
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 环境参数配置
parking_spot = (2.5, 5.0)
bounds = (0, 15, 0, 10)

# 无障碍物配置
obstacles = []

# 车辆参数
car_params = {
    'length': 3.2,
    'width': 1.5,
    'wheelbase': 2.0,
    'max_steer': 45
}

# 初始与目标位姿
start_pose = (5.0, 8.0, 0)
target_pose = (
    parking_spot[0]/2 + 0.5,
    parking_spot[1]/2 + 0.2,
    90
)

# ==================== 运动学模型 ====================
class KinematicModel:
    def __init__(self, car_params):
        self.L = car_params['wheelbase']
        self.max_steer = np.radians(car_params['max_steer'])
        self.min_turn_radius = self.L / np.tan(self.max_steer)

    def move(self, x, y, theta, steer, distance, step=0.2):
        theta_rad = np.radians(theta)
        actual_steer = np.clip(steer, -self.max_steer, self.max_steer)

        dx = step * np.cos(theta_rad)
        dy = step * np.sin(theta_rad)
        dtheta = np.degrees(step * np.tan(actual_steer) / self.L)

        sign = 1 if distance >= 0 else -1
        path = []
        for _ in range(int(abs(distance)/step)):
            x += dx * sign
            y += dy * sign
            theta = (theta + dtheta * sign) % 360
            path.append((x, y, theta))
        return path

# ==================== Hybrid A*算法 ====================
class HybridAStar:
    def __init__(self, bounds, obstacles):
        self.xy_res = 0.6
        self.theta_res = 15
        self.max_search_steps = 100000
        self.step_size = 1.0

        self.bounds = bounds
        self.obstacles = obstacles

        # 关闭独立可视化窗口
        self.visualization = False  # 修改点1：禁用独立窗口

    def heuristic(self, pose, target):
        dx = target[0] - pose[0]
        dy = target[1] - pose[1]
        dist = np.hypot(dx, dy) * 0.9

        target_rad = np.radians(target[2])
        current_rad = np.radians(pose[2])
        direction_score = np.cos(target_rad - current_rad)

        angle_diff = np.abs((pose[2] - target[2]) % 360)
        angle_cost = min(angle_diff, 360 - angle_diff) / 120

        return dist + (1 - direction_score) * 1.2 + angle_cost * 1.5

    def plan(self, start, target):
        open_heap = []
        closed = set()
        km = KinematicModel(car_params)
        heappush(open_heap, (self.heuristic(start, target), 0, start, None))

        came_from = {}
        step_count = 0

        while open_heap and step_count < self.max_search_steps:
            current_priority, current_cost, current, parent = heappop(open_heap)
            step_count += 1

            if step_count % 1000 == 0:
                print(f"已探索: {step_count} 步 | 待探索节点: {len(open_heap)}")

            if self._reached_goal(current, target):
                print(f"\n路径规划成功! 总搜索步数: {step_count}")
                return self._reconstruct_path(came_from, current)

            discretized = (
                round(current[0]/self.xy_res)*self.xy_res,
                round(current[1]/self.xy_res)*self.xy_res,
                round(current[2]/self.theta_res)*self.theta_res % 360
            )
            if discretized in closed:
                continue
            closed.add(discretized)

            steering_angles = np.linspace(-car_params['max_steer'],
                                        car_params['max_steer'], 11)
            for steer in steering_angles:
                for direction in [1, -1]:
                    path = km.move(current[0], current[1], current[2],
                                 np.radians(steer), direction*self.step_size)
                    if not path:
                        continue
                    new_pose = path[-1]

                    if self._check_collision(new_pose):
                        continue

                    new_cost = current_cost + self.step_size
                    priority = new_cost + self.heuristic(new_pose, target)

                    if new_pose not in came_from or new_cost < came_from[new_pose][1]:
                        heappush(open_heap, (priority, new_cost, new_pose, current))
                        came_from[new_pose] = (current, steer, direction, new_cost)

        print(f"\n路径规划失败！剩余开放节点: {len(open_heap)}")
        return None

    def _reached_goal(self, pose, target):
        in_parking_area = (
            (target[0] - parking_spot[0]/2 < pose[0] < target[0] + parking_spot[0]/2) and
            (target[1] - parking_spot[1]/2 < pose[1] < target[1] + parking_spot[1]/2)
        )
        theta_diff = np.abs((pose[2] - target[2]) % 360)
        angle_ok = min(theta_diff, 360 - theta_diff) < 25
        return in_parking_area and angle_ok

    def _check_collision(self, pose):
        car_poly = Polygon(self._get_car_corners(pose))
        x_min, x_max, y_min, y_max = self.bounds
        buffer = 0.5
        if (car_poly.bounds[0] < x_min - buffer or
            car_poly.bounds[2] > x_max + buffer or
            car_poly.bounds[1] < y_min - buffer or
            car_poly.bounds[3] > y_max + buffer):
            return True
        return False

    def _get_car_corners(self, pose):
        x, y, theta = pose
        l = car_params['length']/2
        w = car_params['width']/2
        corners = np.array([[-l, -w], [l, -w], [l, w], [-l, w]])
        theta_rad = np.radians(theta)
        rot = np.array([[np.cos(theta_rad), -np.sin(theta_rad)],
                        [np.sin(theta_rad), np.cos(theta_rad)]])
        return np.dot(corners, rot.T) + [x, y]

    def _reconstruct_path(self, came_from, current):
        path = [(current, 0, 0)]
        while current in came_from:
            current, steer, direction, _ = came_from[current]
            path.append((current, steer, direction))
        path.reverse()
        print(f"生成路径段数: {len(path)}")
        return path

# ==================== 主程序 ====================
if __name__ == "__main__":
    # 创建单一图形窗口
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_title("自动泊车系统")
    ax.set_xlim(*bounds[:2])
    ax.set_ylim(*bounds[2:])
    ax.set_aspect('equal')

    # 绘制静态元素
    ax.add_patch(Rectangle((bounds[0], bounds[2]),
                         bounds[1]-bounds[0], bounds[3]-bounds[2],
                         edgecolor='gray', fill=False, linewidth=3))
    ax.add_patch(Rectangle((0,0), parking_spot[0], parking_spot[1],
                         edgecolor='blue', fill=False, linewidth=2, linestyle='--'))

    # 初始化车辆图形
    car_graphic = Rectangle((0,0), car_params['length'], car_params['width'],
                           edgecolor='red', fill=False, linewidth=2)
    ax.add_patch(car_graphic)

    # 执行路径规划
    planner = HybridAStar(bounds, obstacles)
    print("开始路径规划...")
    path = planner.plan(start_pose, target_pose)

    if path is None:
        print("\n规划失败，建议调整初始位置或参数")
        sys.exit(1)

    # 路径平滑处理
    def smooth_path(path, interpolation=5):
        smoothed = []
        for i in range(len(path)-1):
            start = path[i][0]
            end = path[i+1][0]
            for t in np.linspace(0, 1, interpolation+1)[:-1]:
                x = start[0] + t*(end[0]-start[0])
                y = start[1] + t*(end[1]-start[1])
                theta_diff = (end[2] - start[2]) % 360
                if theta_diff > 180: theta_diff -= 360
                theta = start[2] + t*theta_diff
                smoothed.append( ((x,y,theta%360), 0, 0) )
        smoothed.append(path[-1])
        return smoothed

    smoothed = smooth_path(path, interpolation=8)

    # 动画函数
    def animate(frame):
        if frame >= len(smoothed):
            return []
        pose, _, _ = smoothed[frame]
        x, y, theta = pose

        # 精确计算车辆位置
        dx = car_params['length']/2 * np.cos(np.radians(theta))
        dy = car_params['length']/2 * np.sin(np.radians(theta))
        car_graphic.set_xy((
            x - dx - car_params['width']/2*np.sin(np.radians(theta)),
            y - dy + car_params['width']/2*np.cos(np.radians(theta))
        ))
        car_graphic.angle = theta
        return [car_graphic]

    # 运行动画
    ani = FuncAnimation(fig, animate,
                       frames=len(smoothed)+20,
                       interval=30,
                       blit=True)
    plt.show()

