#!/usr/bin/env python3
"""
handeye_verify.py

最小验证脚本：计算 p_tool = R * p_cam + t，便于你把 compute_in_hand 的输出 (R,t)
或手工粘贴的 R_manual / t_manual 填入后运行，快速核对标定结果在物理安装中的含义。

用法：
 - 首选：脚本会尝试调用 hand_eye_calibration_gemini335_gen72.compute_in_hand.func()
   来自动获取 R,t（如果该函数在你的环境中能运行并且所需数据可用）。
 - 备选：若自动调用失败，请把 compute_in_hand 得到的 R 和 t 手动粘到脚本中的
   R_manual 和 t_manual 变量（用 Python 列表形式），然后重新运行脚本。

输出：
 - 打印 R、t（米与毫米），并为一组 sample p_cam 点计算对应的 p_tool，便于与示教器/可视化比对。
"""
import numpy as np

# Try to import compute_in_hand.func() to obtain R,t automatically.
try:
    from hand_eye_calibration_gemini335_gen72.compute_in_hand import func as _compute_func
except Exception as _e:
    _compute_func = None

# If automatic call fails, paste your compute_in_hand outputs here as Python lists.
# Example format (uncomment and replace with your values):
R_manual = [[ 0.99828818 , -0.05394175 , -0.02260532],
            [0.05461621 , 0.99804563 , 0.03036413],
            [0.02092325 , -0.03154676  , 0.99928325]]
t_manual = [[-0.00835531,  -0.05416739, 0.11573456]]
# 使用手动提供的 R_manual / t_manual（当 compute_in_hand.func() 不可用时）
# 如果你想通过 compute_in_hand 自动获取，请确保该模块在运行环境中可导入并成功执行。

def get_R_t():
    if _compute_func is not None:
        try:
            print("调用 compute_in_hand.func() 获取 R, t ...")
            R, t = _compute_func()
            R = np.array(R)
            t = np.array(t).reshape(3, 1)
            print("成功从 compute_in_hand 获取 R,t。")
            return R, t
        except Exception as e:
            print("compute_in_hand.func() 调用失败：", e)
    if R_manual is not None and t_manual is not None:
        R = np.array(R_manual)
        t = np.array(t_manual).reshape(3, 1)
        print("使用脚本中手动提供的 R_manual / t_manual。")
        return R, t
    raise RuntimeError("未获得 R/t。请确保 compute_in_hand.func() 可用，或把 R_manual/t_manual 粘入脚本。")

def mm(x):
    return x * 1000.0

def main():
    R, t = get_R_t()
    print("\n=== hand-eye 验证 ===")
    print("R (rotation matrix):")
    print(R)
    print("\nt (translation) [m]:", t.ravel())
    print("t [mm]:", mm(t.ravel()))

    # sample camera points in meters (7 points)
    pts = np.array([
        [0.0, 0.0, 0.0],
        [0.05, 0.0, 0.0],
        [-0.05, 0.0, 0.0],
        [0.0, 0.05, 0.0],
        [0.0, -0.05, 0.0],
        [0.0, 0.0, 0.05],
        [0.0, 0.0, -0.05],
    ])

    print("\nMapping sample points p_tool = R * p_cam + t")
    print("{:<20} {:<30} {:<30}".format("p_cam [m]", "p_tool [m]", "p_tool [mm]"))
    for p in pts:
        p_cam = p.reshape(3, 1)
        p_tool = R.dot(p_cam) + t
        p_tool_mm = mm(p_tool.ravel())
        print("{:<20} {:<30} {:<30}".format(
            str(p.ravel()),
            np.array2string(p_tool.ravel(), precision=6, separator=', '),
            np.array2string(p_tool_mm, precision=3, separator=', ')
        ))

    # origin check
    print("\nCheck origin mapping: p_cam=[0,0,0] -> p_tool should equal t")
    p0 = np.zeros((3, 1))
    print("p_tool (from formula):", (R.dot(p0) + t).ravel())
    print("t.ravel():", t.ravel())
    print("\n=== 结束 ===\n")
    print("说明：如果 p_tool 与示教器/物理测量不一致，请确认：")
    print(" - right_t 单位是否为米（脚本以米为单位输出）；若为毫米请除以1000.")
    print(" - 标定采集时使用的工具坐标系是否等于当前运行时的工具坐标系。")

if __name__ == "__main__":
    main()