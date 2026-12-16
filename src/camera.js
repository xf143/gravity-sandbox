// 轨道相机：绕目标点旋转，球坐标表示（yaw 水平角 / pitch 俯仰角 / distance 距离）
// 交互只改"目标姿态"，真正的姿态每帧按指数阻尼逼近目标，所以拖拽、缩放、切换预设都是平滑的
import { mat4LookAt, mat4Perspective, mat4Multiply, normalize, cross } from './math.js';

export class OrbitCamera {
  constructor(fovDeg = 45) {
    this.fov = fovDeg * Math.PI / 180;   // 竖直视场角（弧度）
    this.target = [0, 0, 0];             // 当前注视点
    this.tTarget = [0, 0, 0];            // 目标注视点（平滑逼近用）
    this.yaw = 0.45; this.pitch = 0.35; this.distance = 10;
    this.tYaw = 0.45; this.tPitch = 0.35; this.tDistance = 10;

    // 每帧 update 后得到的结果缓存
    this.eye = [0, 0, 10];
    this.right = [1, 0, 0];
    this.up = [0, 1, 0];
    this.fwd = [0, 0, -1];
    this.viewProj = new Float32Array(16);
    this.viewShift = 0;   // 投影横向偏移（NDC）：面板占画面右侧时把场景中心移到未被遮挡区域中心
  }

  // 瞬间把当前姿态与目标姿态都设成同一组值（用于加载预设时避免从远处飞过来）
  snapPose({ yaw, pitch, distance, target = [0, 0, 0] }, aspect) {
    this.yaw = this.tYaw = yaw;
    this.pitch = this.tPitch = pitch;
    this.distance = this.tDistance = distance;
    this.target = [...target];
    this.tTarget = [...target];
    this.update(0, aspect);
  }

  // 平滑地切到新机位（预设切换时的运镜）
  setPose({ yaw, pitch, distance, target = [0, 0, 0] }) {
    this.tYaw = yaw;
    this.tPitch = pitch;
    this.tDistance = distance;
    this.tTarget = [...target];
  }

  // 拖拽旋转：像素位移直接加到目标角度上
  rotate(dYaw, dPitch) {
    this.tYaw += dYaw;
    this.tPitch = Math.max(-1.45, Math.min(1.45, this.tPitch + dPitch));
  }

  // 滚轮缩放：乘一个系数
  zoom(factor) {
    this.tDistance = Math.max(0.4, Math.min(300, this.tDistance * factor));
  }

  // 右键拖拽平移注视点：沿相机右向/上向移动，位移按距离缩放，保证手感一致
  pan(dxPx, dyPx) {
    const k = this.tDistance * 0.0011;
    for (let i = 0; i < 3; i++) {
      this.tTarget[i] += (-this.right[i] * dxPx + this.up[i] * dyPx) * k;
    }
  }

  // 每帧调用：把当前姿态平滑逼近目标姿态，并重算相机基向量与 VP 矩阵
  update(dt, aspect) {
    const k = dt > 0 ? 1 - Math.exp(-dt * 9) : 1;   // 指数阻尼系数（帧率无关）
    this.yaw += (this.tYaw - this.yaw) * k;
    this.pitch += (this.tPitch - this.pitch) * k;
    this.distance += (this.tDistance - this.distance) * k;
    for (let i = 0; i < 3; i++) {
      this.target[i] += (this.tTarget[i] - this.target[i]) * k;
    }

    // 球坐标 → 相机位置：pitch 控制上下，yaw 控制左右
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    this.eye = [
      this.target[0] + this.distance * cp * sy,
      this.target[1] + this.distance * sp,
      this.target[2] + this.distance * cp * cy,
    ];

    // 相机基向量：前向（由相机指向注视点）、右向、上向
    this.fwd = normalize([
      this.target[0] - this.eye[0],
      this.target[1] - this.eye[1],
      this.target[2] - this.eye[2],
    ]);
    this.right = normalize(cross(this.fwd, [0, 1, 0]));
    this.up = cross(this.right, this.fwd);

    // 视图矩阵 V、投影矩阵 P，相乘得到 VP（与课程 MVP 的 P·V 一致）
    const view = mat4LookAt(this.eye, this.target, [0, 1, 0]);
    const proj = mat4Perspective(this.fov, aspect, 0.05, 500);
    // 离轴投影：clip.x += viewShift * clip.w（等价于把整个场景在屏幕上横向平移）
    // 矩阵里只需改第 0 行第 2 列（列主序下标 8），由 0 变为 -viewShift
    if (this.viewShift) proj[8] = -this.viewShift;
    this.viewProj = mat4Multiply(proj, view);
  }

  // 屏幕像素（原点左上）→ 世界空间射线方向
  // 原理：在相机坐标系里构造穿过该像素的射线（NDC x/y 乘半视场正切），再用相机三基向量转回世界空间
  // 注意要减去投影横向偏移 viewShift，否则有面板时射线会偏
  screenRay(px, py, w, h) {
    const tanHalf = Math.tan(this.fov / 2);
    const aspect = w / h;
    const nx = (px / w) * 2 - 1 - this.viewShift;
    const ny = 1 - (py / h) * 2;
    const dir = normalize([
      this.fwd[0] + this.right[0] * nx * tanHalf * aspect + this.up[0] * ny * tanHalf,
      this.fwd[1] + this.right[1] * nx * tanHalf * aspect + this.up[1] * ny * tanHalf,
      this.fwd[2] + this.right[2] * nx * tanHalf * aspect + this.up[2] * ny * tanHalf,
    ]);
    return { origin: [...this.eye], dir };
  }

  // 屏幕像素 → 与"过注视点、垂直于视线"的平面求交，返回世界坐标点
  // 用途：放置天体时决定落点（鼠标在哪，天体就落在当前镜头正对的那个平面上）
  screenToPlane(px, py, w, h) {
    const { origin, dir } = this.screenRay(px, py, w, h);
    // 平面法线就是视线方向 fwd；平面过 target
    const denom = dir[0] * this.fwd[0] + dir[1] * this.fwd[1] + dir[2] * this.fwd[2];
    const distToPlane =
      (this.target[0] - origin[0]) * this.fwd[0] +
      (this.target[1] - origin[1]) * this.fwd[1] +
      (this.target[2] - origin[2]) * this.fwd[2];
    const t = distToPlane / denom;
    return [
      origin[0] + dir[0] * t,
      origin[1] + dir[1] * t,
      origin[2] + dir[2] * t,
    ];
  }
}
