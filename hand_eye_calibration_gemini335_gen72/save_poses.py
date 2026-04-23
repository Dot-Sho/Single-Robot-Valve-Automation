"""

眼在手上 计算得是 相机相对于机械臂末端 齐次变换矩阵
计算 这个矩阵需要得是  标定板相对于相机得次变换矩阵 * 相机相对于机械臂末端得齐次变换矩阵 * 机械臂末端相对于基座得齐次变换矩阵

机械臂末端相对于基座得齐次变换矩阵（也就是机械臂位姿变换得齐次变换矩阵）

"""
import csv

import numpy as np


def euler_angles_to_rotation_matrix(rx, ry, rz):
    # 计算旋转矩阵
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(rx), -np.sin(rx)],
                   [0, np.sin(rx), np.cos(rx)]])

    Ry = np.array([[np.cos(ry), 0, np.sin(ry)],
                   [0, 1, 0],
                   [-np.sin(ry), 0, np.cos(ry)]])

    Rz = np.array([[np.cos(rz), -np.sin(rz), 0],
                   [np.sin(rz), np.cos(rz), 0],
                   [0, 0, 1]])

    R = Rz@Ry@Rx

    return R


def pose_to_homogeneous_matrix(pose):

    x, y, z, rx, ry, rz = pose
    R = euler_angles_to_rotation_matrix(rx, ry, rz)
    t = np.array([x, y, z]).reshape(3, 1)

    H = np.eye(4)
    H[:3, :3] = R
    H[:3, 3] = t[:, 0]

    return H


def save_matrices_to_csv(matrices, file_name):

    rows, cols = matrices[0].shape
    num_matrices = len(matrices)
    combined_matrix = np.zeros((rows, cols * num_matrices))

    for i, matrix in enumerate(matrices):
        combined_matrix[:, i * cols: (i + 1) * cols] = matrix

    with open(file_name, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        for row in combined_matrix:
            csv_writer.writerow(row)


def poses_main(filepath):

    # 打开文本文件
    with open(filepath, "r", encoding="utf-8") as f:
        # 读取文件中的所有行
        lines = f.readlines()
    # 定义一个空列表，用于存储结果

    # 遍历每一行数据
    lines = [float(i) for line in lines for i in line.split(',')]

    matrices = []
    for i in range(0,len(lines),6):
        matrices.append(pose_to_homogeneous_matrix(lines[i:i+6]))


    # 将齐次变换矩阵列表存储到 CSV 文件中
    save_matrices_to_csv(matrices, f'RobotToolPose.csv')
    
    
    
#   left
#  2025-04-28 16:50:22 - __main__ - INFO: 旋转矩阵是:
#  [[ 0.00167355 -0.87887502  0.47704915]
#  [-0.06794314  0.47584751  0.87689958]
#  [-0.99768779 -0.03387975 -0.05891718]]
# 2025-04-28 16:50:22 - __main__ - INFO: 平移向量是:
#  [[ 0.12926978]
#  [-0.15773589]
#  [-0.0563363 ]]
# 2025-04-28 16:50:22 - __main__ - INFO: 四元数是：
#  [-0.38234252  0.61909029  0.34042685  0.59552579]


#   
# 2025-04-28 17:03:12 - __main__ - INFO: 旋转矩阵是:
#  [[ 0.03977344 -0.85839859  0.51143908]
#  [-0.00825378 -0.51210887 -0.85888089]
#  [ 0.99917463  0.02993934 -0.02745336]]
# 2025-04-28 17:03:12 - __main__ - INFO: 平移向量是:
#  [[ 0.11143642]
#  [ 0.15958073]
#  [-0.05501645]]
# 2025-04-28 17:03:12 - __main__ - INFO: 四元数是：
#  [ 0.62835811 -0.3448083   0.60101624  0.35362806]
# right