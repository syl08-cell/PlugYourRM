
# custom/schemes/your_scheme/your_tracker.py
"""你的跟踪器：一帧观测进，一帧预测出；火控在内部自己发 ShotSolution。

契约（core/interfaces/tracker.py）：
    输入     Observation + SelfState
    输出     List[Prediction]，第一条是"该打谁"
    没目标   返回空列表

云台只认 ShotSolution —— 要让云台动，必须在 step() 里
public_bus().publish(PublicMessages.CONTROL, solution)。


一、整体结构（对应 docs/writing_your_tracker.md 的升级路径）

    数据关联  每块板一条 track；最近邻 + 门限，门限小于相邻板间距
    状态估计  每条 track 一个匀速 KalmanFilter（位置 + 速度，6 维）
    旋转模型  在 KF 之上再估"绕车中心的转动"：圆心 + 半径 + 角速度
    选板      按"离当前瞄点角度 + 距离 + 目标类型"打分
    火控      弹道解 yaw / pitch / 飞行时间 -> 前推瞄点 -> 判该不该开火


二、两个必须解释的设计决定

**1）内部一律用世界系。**
cfg.sim.frame 默认是 G（相对云台中心）。自车一动，G 系里的"静止目标"
也在动，速度估计会被自车运动污染。所以观测进来先加 gimbal.pos 换成世界系，
出去时再减回去。跟踪器内部只认世界系。

**2）为什么要"圆心 + 角速度"模型，而不只用匀速模型。**
装甲板不是直线运动的。一辆小陀螺以 omega 旋转时，板的轨迹是圆，
而匀速模型（CV）只会沿切线直着推——角速度越大，前推 0.2 s 的偏差越大：

    omega = 2 rad/s -> 0.2 s 转 23 度，误差几厘米
    omega = 6 rad/s -> 0.2 s 转 69 度，误差半米以上（实测命中率掉到 0）

关键洞察：**板的法向永远背离车心**。所以对同一条 track 的历史样本
    pos_i = center + r * n_i
是关于 (center, r) 的**线性**方程（n_i 是板的世界法向）。四个以上样本
就能最小二乘解出圆心和半径，再从 psi 的历史差分得到 omega。前推就变成
"绕圆心转 omega*delay"，而不是"沿切线直推"。

这个模型对前哨站的旋转塔同样成立（它也是绕自身轴匀速转），
所以一套代码同时修好小陀螺和前哨。


三、同一个时间戳只更新一次

sensor_fps=50，而 keeper 按 300 Hz 叫 tick()，同一份 Observation 会被反复
送进来。时间戳没变就跳过量测更新，否则滤波器会被同一帧更新六次。
"""
#总线：公告板
#火控：打谁？云台转到多少度？这一帧要不要扣扳机？
#电控：接不接收这个建议；云台电机怎么转；扳机能不能真的扣下去；弹丸什么时候出膛。
#调用工具
#import 工具包：把整个工具箱搬进来，用的时候写 工具包.工具
from __future__ import annotations #提前打个招呼

import math
#math.atan2(y, x)：算角度
#math.hypot(x, y)：算斜边长度
#math.cos / math.sin：算三角函数
#math.pi：圆周率
#math.radians(0.3)：把 0.3 度换成弧度
from collections import deque#deque两头都能进出的队列，这里用来存一条轨迹最近的历史点
from dataclasses import dataclass, field#@dataclass:不用自己写一大堆 __init__//field:每个对象都新建一个自己的列表
from typing import Deque, Dict, List, Optional, Tuple
#Deque：双端队列的类型写法。
#Dict[int, _Track]：字典，键是整数，值是 _Track。
#List[Prediction]：装 Prediction 的列表。
#Optional[float]：要么是小数，要么是空（None）。
#Tuple[np.ndarray, np.ndarray, float]：固定三个东西的元组。
import numpy as np#as另一个名字
#np.asarray(...)：转成数组
#np.zeros(...)、np.eye(...)：造全 0、造单位矩阵
#np.linalg.norm(...)：求长度
#A @ B：矩阵乘法
#np.all(...)、np.any(...)：判断是不是全都/至少一个满足

from config import cfg#整个项目的配置总表
from core.algorithms.filters.kalman import KalmanFilter#卡尔曼滤波器
from core.algorithms.math.angle import safe_angle_sub#拿safe_angle_sub函数算两个角度之间的差，并且处理好 ±180 度跨界的问题
from core.algorithms.math.transform import rpy_to_R#“横滚、俯仰、偏航”三个角，变成一个 3×3 的旋转矩阵
from core.bus import public_bus#public_bus() 会拿到“公开总线”这个对象。这个文件里用它发控制指令
from core.bus.dataflow import Prediction, ShotSolution
#Prediction：给渲染看的预测，里面装“目标未来在哪、朝哪、时间戳”等。
#ShotSolution：给电控用的控制指令，里面装“云台 yaw、pitch、提前量、要不要开火”等。这个文件的 step() 最后返回 Prediction，同时把 ShotSolution 发到总线。
from core.bus.messages import PublicMessages#发消息时要告诉总线“发到哪个频道”
from core.bus.public_bus import debug_plot, debug_text
#debug_plot(...)：把数值发到曲线面板，画成线。
#debug_text(...)：把一句话发到信息面板，显示在屏幕上。
# 在游戏里看到轨迹号、距离、转速、开火状态
from core.entities.property.entity_types import EntityType, TargetType
#EntityType：具体是什么实体，比如 EntityType.Rune（符）、EntityType.Outpost（前哨）。
#TargetType：粗一点的分类，只有 ROBOT、OUTPOST、RUNE 三种，用来决定预测发到哪条通道。
from core.interfaces.tracker import Tracker, register_tracker
#Tracker：跟踪器的“父类/接口”，规定必须有一个 step()。
#register_tracker：注册用的装饰器。
from custom.components.traj_solvers.tjurm_traj_solver import TjurmTrajSolver#弹道解算器

# ------------------------------------------------------------------ 可调参数
_STATE_DIM = 6            #记6个数 [x, y, z（在哪）, vx, vy, vz（多快）]
                          #噪声：随机误差
_ACCEL_NOISE = 20.0       # 过程噪声谱密度 (m^2/s^3)我允许目标偷偷加速多少
_MEAS_SIGMA = 0.06        # 单帧位置噪声 (m)。实测约束 PnP 后约 2~3 cm，留余量
_INIT_POS_VAR = 0.25      # 位置方差
_INIT_VEL_VAR = 25.0      # 速度方差

# 关联门限必须**小于相邻装甲板的间距**，否则观测会被配到隔壁那块板上，
# 两条 track 互相拽、位姿来回跳（现象是"观测准、跟踪飘"）。
# 参考间距：步兵板在 length/2 半径上，间距约 0.5 m；
# 前哨三块板在半径 0.275 m 的圆上，间距 0.275*sqrt(3) ≈ 0.476 m。
_GATE_BASE = 0.18
_GATE_GROWTH = 1.5
#门限：gate=0.18+1.5*丢了多少秒

_COAST_LIMIT = 0.12       # 最后一次观测后还能"续瞄"多久 (s)
_TRACK_LIFE = 0.35        # 彻底丢失多久后删掉这条 track (s)
_MIN_HITS = 3             # 至少命中几帧才允许被选中

# 旋转模型：历史窗口与有效性判据
_RING_WINDOW = 1.0        # 保留多久的历史 (s)
_RING_MIN_SAMPLES = 4     # 少于这个数不拟合
_RING_MAX_RESIDUAL = 0.06 # 拟合残差 (m) 超过它认为"不是绕轴转"
_RING_RANGE = (0.10, 1.20)  # 半径的合理区间 (m)

_FIRE_YAW_TOL = math.radians(0.3)#转成弧度
_FIRE_PITCH_TOL = math.radians(0.3)#转成弧度
_FIRE_FACING_MIN = 0.20#要求大于 0.2，大约等于“偏离正面不超过 78 度”。再偏就不打，因为打了也大概率擦边或打背面。

_DEFAULT_FLY = 0.20#先假设子弹飞 0.2 秒，用这个时间去猜目标未来位置；后面解出真实飞行时间，会再猜一次。
_FIRE_DELAY = 0.02#从“决定开火”到子弹真正出膛，仿真里延迟 20 毫秒。所以预测命中位置时，要把这 20 毫秒也算进去。

_TYPE_RANK = {TargetType.ROBOT: 0.0, TargetType.OUTPOST: 0.15, TargetType.RUNE: 0.5}
#普通车：加 0前哨：加 0.15符：加 0.5
#分数越小越先打

# ------------------------------------------------------------------ 旋转模型
@dataclass
class _Ring:#装结果的小盒子
    """一条 track 的"绕圆心旋转"模型。

    静止时 center 无意义；只要半径和残差合理就当成有效模型。
    """

    center: np.ndarray#圆心
    radius: float#半径
    omega: float#转多快
    residual: float#圆画得准不准，平均每个点偏离多少米。
    omega_t: float          # omega 对应的时刻。angle = omega * (t - omega_t)


def _fit_ring(samples) -> Optional[_Ring]:
    #samples：输入，一串历史样本。
    #-> Optional[_Ring]：返回值要么是一个 _Ring，要么是 None。
    """从 (t, pos, normal, psi) 样本拟合 center / radius / omega。
    t：时间。
    pos：板心位置。
    normal：板子正面朝外的方向。
    psi：板的偏航角（这个函数里没用到

    模型（**只在水平面内**）：pos_xy = center_xy + r * n_xy（板心的平面位置 = 圆心 + 半径 × 法线的水平方向）
    板绕 z 轴转，法向的水平分量永远从车心指向板心，所以对 (center_xy, r)
    是线性的，直接最小二乘。

    **为什么不用三维。** 装甲板的 z 高度由配置的 high/low_height 决定，
    和安装倾角 theta_0 无关（见 core/entities/rigids/chassis.py：
    rel_pos 的 z 来自 height 字段，而 mount_R 的 x 轴带 sin(theta_0) 的 z 分量）。
    两者不是同一个几何来源，硬套三维模型会在 z 上自相矛盾，
    最小二乘只好折中——实测会把圆心和半径带偏，进而把 omega 低估 15%。
    旋转本来就只发生在水平面内，降到二维既正确又更稳。
    """
    if len(samples) < _RING_MIN_SAMPLES:#
        return None

    A = np.zeros((2 * len(samples), 3), float)
    b = np.zeros(2 * len(samples), float)
    for i, (_t, pos, normal, _psi) in enumerate(samples):
        n_xy = np.asarray(normal, float)[:2]#法线转成数组，只取前两个分量X,Y
        norm_xy = float(np.linalg.norm(n_xy))#算这个水平法线的长度
        if norm_xy < 1e-6:
            return None                    # 板面朝上下，没有水平法向
        n_xy = n_xy / norm_xy#把法线变成单位向量
        A[2 * i:2 * i + 2, 0:2] = np.eye(2)#给第 i 个样本的两行、前两列填单位矩阵
        A[2 * i:2 * i + 2, 2] = n_xy#给这两行的第三列填 n_x、n_y。第三列对应未知数“半径 r”
        b[2 * i:2 * i + 2] = np.asarray(pos, float)[:2]#把观测到的板心 x、y 填到方程右边

    try:#可能解不出来
        # Ridge（很小的正则）：小陀螺在一个窗口里只扫过一小段圆弧，
        # center 的切向分量几乎不可观；完全无正则时最小二乘会把圆心
        # 甩到很远、半径顶到上界。加 1e-3 的岭项把它钉在样本中心附近。
        ATA = A.T @ A
        ATb = A.T @ b
        lam = 1e-3 * float(np.trace(ATA)) / 3.0
        sol = np.linalg.solve(ATA + lam * np.eye(3), ATb)#解方程(AᵀA + lam·I) · sol = Aᵀb
    #sol = [圆心 x, 圆心 y, 半径 r]
    except np.linalg.LinAlgError:#如果矩阵奇异、解不出来，就返回 None，不让程序崩
        return None
    if not np.all(np.isfinite(sol)):#如果解里出现 NaN 或无穷大，也返回 None。
        return None
        #np.isfinite 判断是不是正常数字。
        #np.all 要求三个数全部正常。
        #not 是“不是”。
    center_xy = sol[0:2]#取出圆心，检查是否合理
    radius = float(sol[2])#取出半径
    if not (_RING_RANGE[0] <= abs(radius) <= _RING_RANGE[1]):#半径的绝对值必须在 0.10 到 1.20 米之间
        return None
    radius = abs(radius)

    residual = 0.0
    for _t, pos, normal, _psi in samples:
        n_xy = np.asarray(normal, float)[:2]#再取一次水平法线并归一化。
        n_xy = n_xy / max(float(np.linalg.norm(n_xy)), 1e-9)
        
        residual += float(np.linalg.norm(np.asarray(pos, float)[:2]
                                         - center_xy - radius * n_xy))
        #center_xy + radius * n_xy：按拟合出的圆，这个方向上板心应该在哪。
        #pos[:2]：实际观测到的板心。
        #两者相减，取长度，就是这一个样本的偏差。
        #累加到 residual。
    residual /= len(samples)#平均偏差
    if residual > _RING_MAX_RESIDUAL:
        return None#这根本不是绕圈

    # center 保留样本的平均高度：旋转只动 xy，z 用不着，但保持可读
    center = np.array([center_xy[0], center_xy[1],
                       float(np.mean([np.asarray(s[1], float)[2] for s in samples]))], float)
    #前面只算了圆心的 x、y，这里补一个 z。

    #s[1] 是样本里的 pos。
    #[2] 取 pos 的第三个分量，也就是高度 z。
    #把所有样本的 z 取平均 np.mean。
    #最后拼成三维圆心 [x, y, 平均z]
    """# omega：位置相对圆心的**相位**对时间的最小二乘斜率。
    #
    # 不用 psi 的差分：psi 是"板在绝对系下的偏航"，每转一圈回绕一次，
    # 板在背面时又没有观测（漏一段），跨缺口解包会累错。
    # 位置相位 θ = atan2(p_y - c_y, p_x - c_x) 正是预测时"绕圆心转"的角，
    # 用它估 omega 与预测模型天然一致。"""
    #算转多快（omega）
    ts = np.array([s[0] for s in samples], float)#把所有样本的时间 t 收成一个数组
    thetas = np.array([
        math.atan2(float(pos[1] - center_xy[1]), float(pos[0] - center_xy[0]))
        for _t, pos, _normal, _psi in samples
    ], float)#对每个样本，算“板心相对圆心”的角度
    for i in range(1, len(thetas)):
        thetas[i] = thetas[i - 1] + float(safe_angle_sub(thetas[i], thetas[i - 1]))
    #把角度“接起来”，避免从 +π 跳到 −π 时被当成大跳变。

    #safe_angle_sub(a, b) 算 a 和 b 的最短角度差，结果在 −π 到 π 之间。
    #每一个角度 = 上一个接好的角度 + 这一小段差值。
    #这样角度可以连续累加，比如 350°、355°、360°、365°……
    if float(ts[-1] - ts[0]) < 0.05:
        return None#最后一个时间减第一个时间，如果不到 0.05 秒，说明窗口太短，算转速不可靠，返回 None
    omega = float(np.polyfit(ts, thetas, 1)[0])
    #把“角度”对“时间”拟合一条直线。

    #np.polyfit(ts, thetas, 1)：用一次多项式（直线）拟合。
    #返回两个数：[斜率, 截距]。
    #[0] 取斜率。
    #斜率就是角速度 omega，单位是弧度/秒。
    return _Ring(center=center, radius=radius, omega=omega,
                 residual=residual, omega_t=float(ts[-1]))

#把一个三维点，绕着竖直的 z 轴转一个角度，高度 z 不变
def _rotate_z(vec, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    return np.array([c * x - s * y, s * x + c * y, z], float)
#从正上方看，点 (x, y) 绕原点转一个角度，相当于乘一个旋转矩阵：


#[ new_x ]   [ cos  -sin ]   [ x ]
#[ new_y ] = [ sin   cos ] · [ y ]

# ------------------------------------------------------------------ 单条轨迹
@dataclass#不用初始化
class _Track:
    track_id: int#这条轨迹的编号
    entity_type: EntityType#这条轨迹是什么目标，比如步兵、英雄、前哨、符。
    armor_size: str#这条轨迹对应的板子尺寸，通常是 "small" 或 "large"。
    kf: KalmanFilter#这条轨迹自己的卡尔曼滤波器。
    last_t: float#最后一次“往前预测”的时间。
    last_update: float#最后一次“看到目标、用观测更新”的时间。
    hits: int#这条轨迹一共被观测更新了多少次
    normal_world: np.ndarray#板子正面朝外的方向，在世界坐标里的三维单位向量。
    lit: bool#板子/灯臂亮不亮（符）
    psi: float = 0.0#板子在绝对坐标下的偏航角，默认 0。
    history: Deque = field(default_factory=lambda: deque(maxlen=64))#这条轨迹最近的观测历史
    #maxlen=64：最多存 64 条，再多了自动把最老的挤掉。
    #field(default_factory=...)：每一条轨迹都新建一个自己的 deque，不是所有轨迹共用一个。
    ring: Optional[_Ring] = None#这条轨迹的旋转模型，默认 None，表示“还没算出来 / 不适合绕圈”。
    #历史点够 4 个，并且拟合通过检查，才会变成 _Ring。之后预测时如果有 ring，就绕圆心转；没有就按直线推
    
    #滤波器（卡尔曼滤波）（猜+纠正）[x, y, z, vx, vy, vz]
    @property#让这个函数可以当变量用
    def pos(self) -> np.ndarray:
        return self.kf.x[:3].copy()#把滤波器里前三个数拿出来，复制一份，当作当前位置

    @property
    def vel(self) -> np.ndarray:
        return self.kf.x[3:].copy()#把滤波器里后三个数拿出来，当作当前速度

    #猜“绝对时刻 t”时它在哪
    def predict_at(self, t: float) -> Tuple[np.ndarray, np.ndarray, float]:
        """前推到绝对时刻 t，返回 (位置, 板法向, 角速度)。

        有旋转模型就绕圆心转（这对关联同样重要：小陀螺转过背面时观测会断，
        匀速外推会把门限甩到圆的切线方向，从而丢掉这条 track）；
        否则退回匀速外推。
        """
        ring = self.ring
        if ring is not None:#如果这条轨迹已经拟合出了圆（ring 不是空），就走旋转模型。
            angle = ring.omega * (t - ring.omega_t)#这段时间转过的角度
            offset = self.pos - ring.center#当前板心相对圆心的偏移
            pos = ring.center + _rotate_z(offset, angle)#把这个偏移绕圆心转 angle，再加回圆心，就是“转过去之后板心在哪”。
            return pos, _rotate_z(self.normal_world, angle), ring.omega
            #返回三样：
            #新位置 pos
            #板子的法向也转同样的角度（板子转，朝向也要转）
            #角速度 omega
        
        #没有旋转模型时：按匀速直线推
        dt = t - self.last_t
        return self.pos + self.vel * dt, self.normal_world.copy(), 0.0#self.pos + self.vel * dt：位置 = 当前位置 + 速度 × 时间
    
    #猜“delay 秒后”它在哪
    def predict_aim(self, delay: float) -> Tuple[np.ndarray, np.ndarray, float]:
        """前推 delay 秒（相对当前时刻）。"""
        return self.predict_at(self.last_t + delay)


def _transition(dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """匀速模型的状态转移 F 与过程噪声 Q（连续白噪声加速度模型）。"""
    F = np.eye(_STATE_DIM)
    F[0, 3] = F[1, 4] = F[2, 5] = dt#新状态 = F @ 旧状态 第0行 = [1, 0, 0, dt, 0, 0]
                                                        #旧状态 = [x, y, z, vx, vy, vz]/新 x = 老 x + 速度 × 时间
    #F[0,3] = dt：新的 x = 老的 x + vx × dt
    #F[1,4] = dt：新的 y = 老的 y + vy × dt
    #F[2,5] = dt：新的 z = 老的 z + vz × dt
    q = _ACCEL_NOISE#允许目标偷偷加速的程度
    dt2, dt3, dt4 = dt * dt, dt * dt * dt, dt * dt * dt * dt
    Q = np.zeros((_STATE_DIM, _STATE_DIM))
    for i in range(3):
        Q[i, i] = q * dt4 / 4.0#位置自己的不确定程度。
        Q[i, i + 3] = Q[i + 3, i] = q * dt3 / 2.0#位置和速度之间的“关联不确定”。
        Q[i + 3, i + 3] = q * dt2#速度自己的不确定程度。
    return F, Q
    #F：状态转移矩阵，负责“怎么从旧状态推到新状态”。
    #Q：过程噪声矩阵，负责“这次推动有多不确定”。

def _target_type(entity_type: EntityType) -> TargetType:#把“具体车型”归成“大类”
    if entity_type is EntityType.Rune:
        return TargetType.RUNE
    if entity_type is EntityType.Outpost:
        return TargetType.OUTPOST
    return TargetType.ROBOT


# ------------------------------------------------------------------ 跟踪器
@register_tracker("yours")#类写完后，自动把它登记到“跟踪器名单”里，名字叫 yours
class YourTracker(Tracker):
    description = "我的方案：KF 多目标 + 旋转模型前推 + 弹道火控"

    def __init__(self):
        self.frame = str(cfg.sim.frame).upper()#读坐标配置，检查合法性
        if self.frame not in ("G", "W"):
            raise ValueError(f"sim.frame 必须是 'G' 或 'W'，实得 {self.frame!r}")
            #如果读出来的不是 G 也不是 W，就主动报错，不让程序继续跑。
        
        self.traj = TjurmTrajSolver()#造一个弹道解算器对象，存到 self.traj。

        a = cfg.sim.aim
        self.rune_cooldown = float(a.rune_cooldown)#符的建议冷却时间，转成小数保存
        self.max_range = float(cfg.sim.camera.max_range)#相机最远能看到多远，转成小数。
        self.fire_delay = float(cfg.sim.bullet.fire_delay)#从“决定开火”到“子弹真正出膛”的延迟，转成小数

        self._tracks: Dict[int, _Track] = {}#准备一个空字典，存所有正在跟踪的轨迹。
        self._next_id = 0#下一条新轨迹的编号，从 0 开始。每新建一条，就加 1。
        self._last_t: Optional[float] = None#上一帧处理的时间。

        #同一帧的缓存
        self._cache_t: Optional[float] = None
        self._cache_solution: Optional[ShotSolution] = None
        #因为相机 50 Hz 出帧，算法 300 Hz 被调用，同一帧会被反复送进来。时间戳没变，就不再更新滤波器，只把缓存的 ShotSolution 再发一遍。
        
        self._prev_cmd_t: Optional[float] = None#上一次发控制指令的时间。
        self._prev_yaw = 0.0#上一次的 yaw。
        self._prev_pitch = 0.0#上一次的 pitch。

    # ------------------------------------------------------------ 契约入口
    def step(self, obs, self_state) -> List[Prediction]:
        if obs is None or self_state is None:#开头先挡一下空输入
            return []

        t = float(obs.timestamp)#把观测里的时间转成小数，存到 t。

        # 同一帧被反复送进来：不重复更新滤波器。
        # 控制指令重发一次——电控每帧取最新一份，重发不改变结果。
        if self._cache_t is not None and t == self._cache_t:
            if self._cache_solution is not None:
                public_bus().publish(PublicMessages.CONTROL, self._cache_solution)#但把上次算好的控制指令再发一遍，保证电控每帧都能取到最新指令。
            return []#返回空列表，表示“这一帧没有新的预测”。

        gimbal_pos = np.asarray(self_state.gimbal.pos, float).reshape(3)#把云台中心的世界坐标转成 3 个数的小数数组。

        self._predict_all(t)#让所有轨迹先“往前走”到当前时刻。
        self._associate(obs, t, gimbal_pos)#把这一帧的观测，跟已有的轨迹配对：
        self._prune(t)#删掉太久没更新的轨迹。
        self._last_t = t#记住“这一帧处理到哪个时间了”。

        #从所有轨迹里挑一条分数最低的。
        track = self._select(self_state, t)
        if track is None:#如果一条可用的都没有：
            self._cache_t = t#记下这一帧的时间，表示“这帧处理过了”；
            self._cache_solution = None#把缓存的控制指令清空，避免下一帧重复发旧指令；
            return []

        solution, aim_armor, fly_time = self._build_solution(track, t, self_state)
        #solution：给电控的 ShotSolution，里面有 yaw、pitch、开火建议等。
        #aim_armor：未来时刻的瞄点（世界坐标）。
        #fly_time：子弹飞行时间。
        pred = self._build_prediction(track, t, solution, aim_armor, gimbal_pos)#用瞄点组装一个 Prediction，给渲染画预测点。

        self._cache_t = t
        self._cache_solution = solution#把这一帧的时间和控制指令存起来

        public_bus().publish(PublicMessages.CONTROL, solution)#把控制指令发到 control 频道。
        self._debug(track, solution, self_state)#更新调试面板：轨迹号、距离、转速、开火状态、曲线

        return [pred]#返回一个列表，里面一条预测。

    def reset(self) -> None:#下一局前清空
        self._tracks.clear()
        self._next_id = 0
        self._last_t = None#还没处理过任何帧。
        self._cache_t = None#没有缓存的帧。
        self._cache_solution = None#没有缓存的控制指令。
        self._prev_cmd_t = None#没有“上一帧指令”
        self.traj.reset()

    # ------------------------------------------------------------ 坐标系
    #G 系：以云台中心为原点。目标在云台前面 2 米，rel_pos 就是 (2, 0, 0) 左右。
    #W 系：以场地原点为原点。目标在场地里的绝对位置，比如 (12, 5, 1)。
    #rel_pos:相对、gimbal_pos:云台世界位置
    #世界坐标 = 相对坐标 + 云台世界位置
    #相对坐标 = 世界坐标 − 云台世界位置
    def _to_world(self, rel_pos, gimbal_pos) -> np.ndarray:#把相对云台的坐标翻译成场地绝对坐标
        pos = np.asarray(rel_pos, float).reshape(3)
        return pos if self.frame == "W" else pos + gimbal_pos

    def _from_world(self, pos_world, gimbal_pos) -> np.ndarray:#把场地绝对坐标翻译回相对云台的坐标
        pos = np.asarray(pos_world, float).reshape(3)
        return pos if self.frame == "W" else pos - gimbal_pos

    # ------------------------------------------------------------ 滤波
    def _predict_all(self, t: float) -> None:#所有轨迹先往前猜
        for track in self._tracks.values():
            dt = t - track.last_t#算时间差：从这条轨迹上次预测到现在，过了多久。
            if dt <= 0.0:
                continue#跳过
            F, Q = _transition(dt)
            #用 _transition 造两个矩阵：

            #F：状态怎么从旧时刻推到新时刻。
            #Q：这次推动有多不确定。
            track.kf.predict(F, Q)#让这条轨迹的滤波器往前推一步。
            track.last_t = t#把“上次预测时间”更新成当前时刻。

    def _associate(self, obs, t: float, gimbal_pos) -> None:#这一帧的板，跟哪条轨迹是一伙的
        measurements = []#装这一帧所有“可用观测”
        for armor in obs.obs_armors:#遍历这一帧的每一条观测。
            pos_world = self._to_world(armor.rel_pos, gimbal_pos)#把观测位置换成世界坐标。
            if not np.all(np.isfinite(pos_world)):#如果位置里有 NaN 或无穷大，这条观测就不要了
                continue
            rpy = np.asarray(armor.rel_rpy, float).reshape(3)#把观测里的姿态角 [roll, pitch, yaw] 转成一排三个小数
            normal = rpy_to_R(rpy)[:, 0]#把三个角变成 3×3 旋转矩阵，再取第 0 列。第 0 列就是板子正面朝外的方向，也就是“法向”。
            measurements.append((armor, pos_world, normal, float(rpy[2])))#把四样东西打包

        if not measurements:
            return

        candidates = []
        #给每条轨迹找候选观测
        for track in self._tracks.values():
            gate = _GATE_BASE + _GATE_GROWTH * max(t - track.last_update, 0.0)#算这条轨迹这次允许的“配对范围”
            # 用旋转模型外推到本帧时刻再比距离：小陀螺转过背面时观测会断，
            # 匀速外推会把预测甩到切线方向，白丢一条 track。
            predicted, _n_pred, _w_pred = track.predict_at(t)#把这条轨迹“推到当前时刻”，拿到预测位置。
            for mi, (_armor, pos_world, _normal, _psi) in enumerate(measurements):#遍历每个 观测，mi 是它的编号。
                dist = float(np.linalg.norm(pos_world - predicted))#算“观测位置”和“轨迹预测位置”之间的距离。
                if dist <= gate:#距离在允许范围内
                    candidates.append((dist, track.track_id, mi))#打包
        candidates.sort()#从小到大

        used_tracks, used_meas = set(), set()#准备两个集合，记录“哪些 轨迹 已经配过了”“哪些 观测 已经配过了”
        for _dist, track_id, mi in candidates:
            if track_id in used_tracks or mi in used_meas:
                continue
            used_tracks.add(track_id)#这条轨迹、这个观测都被占用了
            used_meas.add(mi)
            self._update_track(self._tracks[track_id], measurements[mi], t)#更新轨迹

        for mi, (armor, pos_world, normal, psi) in enumerate(measurements):#遍历观测
            if mi not in used_meas:#如果这个观测没被任何轨迹占用，说明它是新目标，开一条新轨迹。
                self._spawn_track(armor, pos_world, normal, psi, t)

    def _spawn_track(self, armor, pos_world, normal, psi, t: float) -> None:#给新目标建档案
        P0 = np.diag([_INIT_POS_VAR] * 3 + [_INIT_VEL_VAR] * 3)#造一个 6×6 的初始“不确定程度”矩阵。
        x0 = np.concatenate([pos_world, np.zeros(3)])#造一个 6 个数的初始状态：位置+速度0
        track = _Track(
            track_id=self._next_id,#用当前的下一个编号。
            entity_type=armor.entity_type,#从观测里拿，是什么车。
            armor_size=armor.armor_size,#板子尺寸。
            kf=KalmanFilter(x0=x0, P0=P0),#新建一个卡尔曼滤波器，初始状态 x0、初始不确定 P0。
            last_t=t,#上次预测时间就是现在。
            last_update=t,#上次看到目标也是现在。
            hits=1,#：刚看到第一帧，命中次数 1。
            normal_world=normal.copy(),#板的法向，复制一份，防止和外面共用同一个数组。
            lit=bool(armor.lit),#亮不亮，转成布尔值。
            psi=float(psi),#偏航角，转成小数。
        )
        track.history.append((t, pos_world.copy(), normal.copy(), float(psi)))#往历史里放第一条样本：
        self._tracks[self._next_id] = track#把新轨迹存进字典，键就是它的编号。
        self._next_id += 1

    def _update_track(self, track: _Track, measurement, t: float) -> None:#用新观测修正老轨迹
        armor, pos_world, normal, psi = measurement
        H = np.zeros((3, _STATE_DIM))#造一个 3×6 的全 0 矩阵。
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0#H @ x=[X,Y,Z]
        
        #准备量测噪声 R(位置观测有多不准)
        R = np.eye(3) * (_MEAS_SIGMA ** 2)#造一个 3×3 的矩阵，对角线上都是 0.06²。
        track.kf.update(pos_world, H, R)#把“观测位置”交给滤波器，让它结合预测做纠正。
        track.last_update = t
        track.hits += 1#命中次数加一。
        track.normal_world = normal.copy()
        track.lit = bool(armor.lit)
        track.psi = float(psi)

        track.history.append((t, pos_world.copy(), normal.copy(), float(psi)))#更新历史
        while track.history and t - track.history[0][0] > _RING_WINDOW:
            track.history.popleft()#如果它距离现在超过 1 秒，就从左边扔掉，直到最老的一条在 1 秒以内。
        # 圆靶是圆盘，没有"绕轴转的板"语义，不做旋转模型
        if track.entity_type is not EntityType.Rune:#如果这不是符，就试着用最近 1 秒的历史，重新画一个圆。
            track.ring = _fit_ring(list(track.history))

    def _prune(self, t: float) -> None:#删掉太久没看到的轨迹
        dead = [tid for tid, tr in self._tracks.items()
                if t - tr.last_update > _TRACK_LIFE]
        for tid in dead:
            del self._tracks[tid]

    # ------------------------------------------------------------ 选板
    def _selection_score(self, track: _Track, self_state, t: float) -> Optional[float]:#一条轨迹的分数
        """一条 track 的分数（越小越该打）；不可用时返回 None。"""
        if track.hits < _MIN_HITS:#这条轨迹至少被看到 3 次，才有资格被选中。
            return None
        if self._last_t - track.last_update > _COAST_LIMIT:#多久没看到它
            return None
        if track.entity_type is EntityType.Rune and not track.lit:#如果它是符，而且灯没亮，就不选。
            return None

        gimbal = self_state.gimbal#后面算角度、算距离，都以云台中心为原点。
        origin = np.asarray(gimbal.pos, float).reshape(3)
        # 用"飞行后的位置"打分：转得快的目标，当前角度和该打的角度不是一回事
        aim, _normal, _omega = track.predict_aim(_DEFAULT_FLY)

        offset = aim - origin#从云台中心指向瞄点的向量。
        dist = float(np.linalg.norm(offset))#向量的长度
        if dist < 0.5 or dist > self.max_range:
            return None

        yaw_t = math.atan2(float(offset[1]), float(offset[0]))
        pitch_t = math.atan2(float(offset[2]),
                             math.hypot(float(offset[0]), float(offset[1])))
        #算“目标方向”和“云台当前方向”差多少。
        angle_err = math.hypot(
            float(safe_angle_sub(yaw_t, float(gimbal.rpy[2]))),
            pitch_t - (-float(gimbal.rpy[1])))

        return angle_err + 0.02 * dist + _TYPE_RANK[_target_type(track.entity_type)]#最终分数

    def _select(self, self_state, t: float) -> Optional[_Track]:#从所有轨迹里挑最小的
        best, best_score = None, float("inf")#float("inf") 是正无穷大，任何正常分数都比它小，所以第一条有效轨迹一定能替换它。
        for track in self._tracks.values():
            score = self._selection_score(track, self_state, t)#给这条轨迹打分。
            if score is not None and score < best_score:#如果分数有效，而且比当前最低分还低，就换成这条轨迹。
                best, best_score = track, score
        return best

    # ------------------------------------------------------------ 弹道与火控
    def _build_solution(self, track: _Track, t: float, self_state):
        """解 (yaw, pitch, 飞行时间)；瞄点按延迟迭代前推。"""
        # 第一轮用固定延迟拿一个飞行时间，第二轮用真实延迟再解一次
        aim, _normal, _omega = track.predict_aim(_DEFAULT_FLY)
        result = self.traj.solve_aim(self._express_for_traj(aim, self_state), self_state)
        fly = _DEFAULT_FLY
        if result is not None:
            fly = result[2]
            aim, _normal, _omega = track.predict_aim(fly + self.fire_delay)
            result = self.traj.solve_aim(
                self._express_for_traj(aim, self_state), self_state)

        if result is None:
            yaw, pitch_up, fly = self._fallback_angles(aim, self_state)
        else:
            yaw, pitch_up, fly = result

        yaw_rate, pitch_rate = self._rates(t, yaw, pitch_up)
        fire, fire_mode, fire_key, cooldown = self._fire_decision(
            track, self_state, yaw, pitch_up, fly)

        solution = ShotSolution(
            yaw=float(yaw),
            pitch=float(pitch_up),
            yaw_rate=float(yaw_rate),
            pitch_rate=float(pitch_rate),
            fire=bool(fire),
            fire_mode=fire_mode,
            fire_key=fire_key,
            cooldown=cooldown,
            timestamp=float(t),
        )
        return solution, aim, float(fly)

    def _express_for_traj(self, aim_world, self_state) -> np.ndarray:
        gimbal_pos = np.asarray(self_state.gimbal.pos, float).reshape(3)
        return self._from_world(aim_world, gimbal_pos)

    def _fallback_angles(self, aim_world, self_state):
        """弹道无解时的直线指向。"""
        muzzle = np.asarray(self_state.muzzle.pos, float).reshape(3)
        d = np.asarray(aim_world, float) - muzzle
        yaw = math.atan2(float(d[1]), float(d[0]))
        pitch_up = math.atan2(float(d[2]),
                              max(math.hypot(float(d[0]), float(d[1])), 1e-6))
        return yaw, pitch_up, _DEFAULT_FLY

    def _rates(self, t: float, yaw: float, pitch_up: float):
        """瞄点视线的角速度（前馈）：相邻两帧角度差 / dt。"""
        if self._prev_cmd_t is None:
            self._prev_cmd_t = t
            self._prev_yaw = yaw
            self._prev_pitch = pitch_up
            return 0.0, 0.0

        dt = t - self._prev_cmd_t
        if dt <= 1e-6:
            return 0.0, 0.0

        yaw_rate = float(safe_angle_sub(yaw, self._prev_yaw)) / dt
        pitch_rate = (pitch_up - self._prev_pitch) / dt
        self._prev_cmd_t = t
        self._prev_yaw = yaw
        self._prev_pitch = pitch_up
        return yaw_rate, pitch_rate

    def _fire_decision(self, track: _Track, self_state, yaw: float,
                       pitch_up: float, fly: float):
        """该不该扣扳机。只判"自瞄视角"的合理性，物理许可归电控。"""
        gimbal = self_state.gimbal
        yaw_err = abs(float(safe_angle_sub(yaw, float(gimbal.rpy[2]))))
        pitch_err = abs(pitch_up - (-float(gimbal.rpy[1])))
        on_target = yaw_err < _FIRE_YAW_TOL and pitch_err < _FIRE_PITCH_TOL

        # 命中那一刻板法向是否还朝着自车（转了背面当然打不中）
        _aim, normal, _omega = track.predict_aim(fly + self.fire_delay)
        to_me = np.asarray(gimbal.pos, float).reshape(3) - track.pos
        norm = float(np.linalg.norm(to_me))
        facing = 0.0 if norm < 1e-6 else float(np.dot(normal, to_me / norm))

        if track.entity_type is EntityType.Rune:
            # 符用连发 + 0.8 s 建议冷却，不是"单发 + fire_key"。
            # single 模式下 fire_key 不变会被电控判 same_target 永久锁死，
            # 同一块灯臂漏了就补不了第二发。灯臂窗口 2.5 s，0.8 s 能打 3 发。
            fire = bool(track.lit and on_target)
            return fire, "auto", int(track.track_id), self.rune_cooldown

        fire = bool(on_target and facing > _FIRE_FACING_MIN)
        return fire, "auto", None, 0.0

    # ------------------------------------------------------------ 输出
    def _build_prediction(self, track: _Track, t: float, solution: ShotSolution,
                          aim_world: np.ndarray, gimbal_pos: np.ndarray) -> Prediction:
        pred_pos = self._from_world(aim_world, gimbal_pos)
        return Prediction(
            target_type=_target_type(track.entity_type),
            center=pred_pos.copy(),
            armors=[pred_pos.copy()],
            timestamp=float(t),
            is_tracking=True,
            aim_rate=np.array([solution.yaw_rate, solution.pitch_rate], float),
        )

    # ------------------------------------------------------------ 调试
    def _debug(self, track: _Track, solution: ShotSolution, self_state) -> None:
        """曲线面板 + 信息面板的数据源（不发就一直是 no data）。"""
        gimbal_pos = np.asarray(self_state.gimbal.pos, float).reshape(3)
        offset = track.pos - gimbal_pos
        obs_yaw = math.atan2(float(offset[1]), float(offset[0]))
        obs_pitch = math.atan2(float(offset[2]),
                               math.hypot(float(offset[0]), float(offset[1])))

        debug_plot(obs_yaw=obs_yaw, obs_pitch=obs_pitch,
                   pred_yaw=solution.yaw, pred_pitch=solution.pitch)

        dist = float(np.linalg.norm(offset))
        spin = "-" if track.ring is None else f"{track.ring.omega:+.1f}"
        status = "fire" if solution.fire else "hold"
        debug_text(
            f"id={track.track_id} {track.entity_type.name} dist={dist:.2f} "
            f"spin={spin} {status}",
            color=(255, 255, 0) if solution.fire else (200, 200, 200))
