// 所有 GLSL 着色器源码（WebGL2 / GLSL ES 3.00）
// 分四类：
//   1) 物理 GPGPU：kick / drift / force / 拖尾拷贝 / 能量统计与归约
//   2) 场景渲染：程序化星空、粒子点精灵、世界空间拖尾
//   3) 黑洞后处理：屏幕空间引力透镜 + 光子环 + 吸积盘
//   4) 通用后处理：HDR Bloom 链 + ACES 色调映射合成

// ---- 全屏三角形带通用顶点着色器：把 aPos（[-1,1] 方形）直接铺满屏幕，vUV 是 0..1 纹理坐标 ----
const VS_FULL = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
out vec2 vUV;
void main() {
  vUV = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

// ---- 物理：速度踢半步 vel += acc * (dt/2)（kick1 与 kick2 共用这个着色器）----
const FS_KICK = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uVel;   // vx,vy,vz,radius
uniform sampler2D uAcc;   // ax,ay,az,死亡标记
uniform sampler2D uPos;   // 只取质量：质量为 0 的槽位不动
uniform float uHalfDt;
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 v = texelFetch(uVel, p, 0);
  vec4 a = texelFetch(uAcc, p, 0);
  float m = texelFetch(uPos, p, 0).w;
  if (m > 0.0) v.xyz += a.xyz * uHalfDt;
  o = v;
}`;

// ---- 物理：位置漂移 pos += vel * dt；顺便处理"被黑洞吞噬"（上一帧 force 打的死亡标记）----
const FS_DRIFT = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uPos;
uniform sampler2D uVel;
uniform sampler2D uAcc;
uniform float uDt;
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 pos = texelFetch(uPos, p, 0);
  if (pos.w <= 0.0) { o = pos; return; }
  vec4 acc = texelFetch(uAcc, p, 0);
  if (acc.w > 0.5) { o = vec4(pos.xyz, 0.0); return; }   // 死亡：质量清零
  vec4 v = texelFetch(uVel, p, 0);
  o = vec4(pos.xyz + v.xyz * uDt, pos.w);
}`;

// ---- 物理：O(N²) 引力加速度 a_i = Σ G·m_j·(r_j-r_i)/(|r|²+ε²)^(3/2) ----
// 每个像素代表一个粒子 i，循环遍历所有粒子 j（uN 个）
// 同时对黑洞做"吞噬判定"：粒子离黑洞（质量 > uBhMass）小于捕获半径就标记死亡
const FS_FORCE = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uPos;
uniform sampler2D uVel;  // 速度 + 渲染半径（半径用来决定每对粒子的软化长度）
uniform ivec2 uRes;      // 粒子网格尺寸（128×128）
uniform int uN;          // 当前活跃粒子数（只循环前 uN 个槽位）
uniform float uG;        // 引力常数（自定单位制 G=1）
uniform float uSoft;     // 基础软化长度
uniform float uRadiusK;  // 软化随粒子半径增大的系数：ε_ij = uSoft + uRadiusK·(r_i + r_j)
uniform float uBhMass;   // 黑洞质量阈值
uniform float uCapture2; // 黑洞捕获半径平方
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 pi = texelFetch(uPos, p, 0);
  float mi = pi.w;
  if (mi <= 0.0) { o = vec4(0.0); return; }   // 空槽/死亡粒子
  float ri = texelFetch(uVel, p, 0).w;
  vec3 a = vec3(0.0);
  float die = 0.0;
  for (int j = 0; j < uN; j++) {
    ivec2 jp = ivec2(j % uRes.x, j / uRes.x);
    vec4 pj = texelFetch(uPos, jp, 0);
    float mj = pj.w;
    if (mj <= 0.0) continue;
    vec3 d = pj.xyz - pi.xyz;
    float d2 = dot(d, d);
    // 软化长度随两个粒子的尺寸增大：大质量天体（星系核、黑洞、放置的重天体）周围被抹平成有限大小的"软核"，
    // 粒子扎进核里受力也有界，时间步长才分辨得过来（否则贴身轨道会把数值积分踢爆）
    float e = uSoft + uRadiusK * (ri + texelFetch(uVel, jp, 0).w);
    float r2 = d2 + e * e;
    float inv = inversesqrt(r2);              // 1 / sqrt(r²+ε²)
    a += uG * mj * d * (inv * inv * inv);      // d / (r²+ε²)^(3/2)
    if (mj > uBhMass && mi <= uBhMass && d2 < uCapture2) die = 1.0;
  }
  o = vec4(a, die);
}`;

// ---- 拖尾拷贝：把当前 pos 纹理拷进 trailTex 的某个槽位 ----
// 通过把视口设成 trailTex 的一列子区域来"只写这一列"，vUV 在视口内仍是 0..1
const FS_TRAILCOPY = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uPos;
uniform ivec2 uRes;
in vec2 vUV;
out vec4 o;
void main() {
  ivec2 p = min(ivec2(vUV * vec2(uRes)), uRes - 1);
  o = texelFetch(uPos, p, 0);   // 存 xyz + 质量；质量用于渲染时跳过已死亡粒子的历史
}`;

// ---- 逐粒子能量：动能 0.5·m·v² + 势能 -0.5·G·m_i·Σ m_j / sqrt(r²+ε²)（加 0.5 防重复计数）----
const FS_ENERGY = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uPos;
uniform sampler2D uVel;
uniform ivec2 uRes;
uniform int uN;
uniform float uG;
uniform float uSoft;
uniform float uRadiusK;
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 pi = texelFetch(uPos, p, 0);
  float mi = pi.w;
  if (mi <= 0.0) { o = vec4(0.0); return; }
  int ii = int(gl_FragCoord.y) * uRes.x + int(gl_FragCoord.x);   // 自己的一维编号
  vec4 vi = texelFetch(uVel, p, 0);
  float ri = vi.w;
  float ke = 0.5 * mi * dot(vi.xyz, vi.xyz);
  float pe = 0.0;
  for (int j = 0; j < uN; j++) {
    if (j == ii) continue;                 // 跳过自己：自己对自己的势能是 0（不跳会多出 -0.5·G·m²/ε 的假能量）
    ivec2 jp = ivec2(j % uRes.x, j / uRes.x);
    vec4 pj = texelFetch(uPos, jp, 0);
    float mj = pj.w;
    if (mj <= 0.0) continue;
    vec3 d = pj.xyz - pi.xyz;
    // 与 force 着色器用同一套逐对软化长度，能量与受力才是同一个哈密顿量（积分稳定性的前提）
    float e = uSoft + uRadiusK * (ri + texelFetch(uVel, jp, 0).w);
    pe += -0.5 * uG * mi * mj * inversesqrt(dot(d, d) + e * e);
  }
  o = vec4(ke + pe, 0.0, 0.0, 0.0);
}`;

// ---- 能量归约：2×2 求和，把纹理逐级缩小一半（128→64→…→1）----
const FS_REDUCE = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uSrc;
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy) * 2;
  vec4 c = texelFetch(uSrc, p, 0)
         + texelFetch(uSrc, p + ivec2(1, 0), 0)
         + texelFetch(uSrc, p + ivec2(0, 1), 0)
         + texelFetch(uSrc, p + ivec2(1, 1), 0);
  o = c;
}`;

// ---- 程序化星空背景：每个像素按视线方向采样 ----
// 深空底色渐变 + 低频星云 + 三层不同尺度的星点（3D 网格哈希生成，随相机旋转这是真实的天球）
const FS_SKY = `#version 300 es
precision highp float;
in vec2 vUV;
out vec4 o;
uniform vec3 uRight;     // 相机右向（世界空间）
uniform vec3 uUp;        // 相机上向
uniform vec3 uFwd;       // 相机前向
uniform float uTanHalf;  // tan(fov/2)
uniform float uAspect;
uniform float uShift;    // 投影横向偏移（NDC）：面板占画面右侧时把场景中心左移

float hash13(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}
vec3 hash33(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}
// 三维值噪声（三线性插值），给星云用
float vnoise(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  vec3 u = f * f * (3.0 - 2.0 * f);
  float a = mix(mix(mix(hash13(i + vec3(0,0,0)), hash13(i + vec3(1,0,0)), u.x),
                    mix(hash13(i + vec3(0,1,0)), hash13(i + vec3(1,1,0)), u.x), u.y),
                mix(mix(hash13(i + vec3(0,0,1)), hash13(i + vec3(1,0,1)), u.x),
                    mix(hash13(i + vec3(0,1,1)), hash13(i + vec3(1,1,1)), u.x), u.y), u.z);
  return a;
}
float fbm(vec3 p) {
  float s = 0.0, amp = 0.5;
  for (int i = 0; i < 4; i++) { s += amp * vnoise(p); p = p * 2.03 + 17.0; amp *= 0.5; }
  return s;
}
// 一层星点：把视线方向映射到 3D 网格（scale 决定疏密），格子内用哈希决定有没有星、星在哪、多亮
vec3 starLayer(vec3 d, float scale, float thresh, float rad, float gain) {
  vec3 q = d * scale;
  vec3 cell = floor(q);
  vec3 f = fract(q) - 0.5;
  vec3 h = hash33(cell);
  if (h.x < thresh) return vec3(0.0);
  vec3 off = (hash33(cell + 19.19) - 0.5) * 0.72;
  float r = length(f - off);
  float spot = smoothstep(rad, 0.0, r);
  spot = spot * spot * spot;
  float bright = 0.25 + 0.75 * h.y * h.y * h.y;
  vec3 tint = mix(vec3(0.72, 0.84, 1.0), vec3(1.0, 0.88, 0.72), h.z);
  return tint * spot * bright * gain;
}
void main() {
  vec2 ndc = vUV * 2.0 - 1.0;
  // 由像素构造世界空间视线方向（与相机屏幕射线一致；减去投影偏移 uShift 抵消镜头平移）
  vec3 d = normalize(uFwd + uRight * ((ndc.x - uShift) * uTanHalf * uAspect) + uUp * (ndc.y * uTanHalf));
  // 深空底色：很暗的蓝黑，随方向上有一点点变化
  vec3 col = mix(vec3(0.004, 0.006, 0.014), vec3(0.008, 0.012, 0.028), smoothstep(-0.6, 0.9, d.y));
  // 淡星云（压低幅度并沿水平方向拉长，做成若隐若现的丝带，避免出现整块色斑）
  float n1 = fbm(vec3(d.x * 3.2, d.y * 1.3, d.z * 3.2) + vec3(4.3));
  float n2 = fbm(vec3(d.x * 4.0, d.y * 1.0, d.z * 4.0) + vec3(-7.1));
  col += vec3(0.05, 0.07, 0.16) * smoothstep(0.50, 0.88, n1) * 0.28;
  col += vec3(0.10, 0.05, 0.13) * smoothstep(0.55, 0.92, n2) * 0.16;
  // 三层星点：大而亮（稀）、中、小而暗（密）
  col += starLayer(d, 46.0, 0.90, 0.105, 1.00);
  col += starLayer(d, 92.0, 0.93, 0.110, 0.55);
  col += starLayer(d, 175.0, 0.95, 0.120, 0.28);
  o = vec4(col, 1.0);
}`;

// ---- 粒子点精灵：顶点着色器 ----
// 不用任何顶点缓冲！靠 gl_VertexID 得到粒子序号，从纹理 texelFetch 读出位置/速度/颜色
// 位置经 VP 矩阵变换（透视投影），点半径按世界半径 / 深度 换算成像素
const VS_PARTICLE = `#version 300 es
precision highp float;
precision highp int;
uniform mat4 uVP;         // 视图投影矩阵 P·V
uniform sampler2D uPos;   // xyz + 质量
uniform sampler2D uVel;   // 速度 + 渲染半径
uniform sampler2D uCol;   // 颜色 + 亮度系数
uniform ivec2 uRes;       // 粒子网格尺寸
uniform float uFocal;     // 焦距（像素）：0.5*高 / tan(fov/2)
uniform float uSizeMul;   // 粒子大小滑块
uniform float uBright;    // 亮度滑块
uniform float uBhMass;    // 黑洞质量阈值（黑洞不画成普通粒子）
uniform int uSel;         // 选中的粒子编号（-1 表示没有选中）
out vec3 vCol;
out float vRing;          // 1 = 选中粒子，片元里额外画一圈细环
out float vCoreScale;     // 点被放大来容纳细环时，核心相对当前点半径的缩放
void main() {
  int idx = gl_VertexID;
  ivec2 p = ivec2(idx % uRes.x, idx / uRes.x);
  vec4 pos = texelFetch(uPos, p, 0);
  float m = pos.w;
  if (m <= 0.0 || m > uBhMass) {          // 空槽/死亡粒子/黑洞：丢到屏幕外不画
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 1.0;
    vCol = vec3(0.0); vRing = 0.0; vCoreScale = 1.0;
    return;
  }
  vec4 clip = uVP * vec4(pos.xyz, 1.0);
  if (clip.w <= 0.001) {                   // 在相机背后
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 1.0;
    vCol = vec3(0.0); vRing = 0.0; vCoreScale = 1.0;
    return;
  }
  gl_Position = clip;
  vec4 vel = texelFetch(uVel, p, 0);
  vec4 col = texelFetch(uCol, p, 0);
  // 点像素尺寸 = 世界半径 × 焦距 / 深度；透视除法后 clip.w 就是深度
  float px = vel.w * uFocal * uSizeMul / clip.w;
  float pxNormal = clamp(px, 1.5, 220.0);
  // 低于最小像素尺寸时按面积守恒衰减亮度：远处小粒子被撑到 1.5px 时不会整体过亮
  float areaFix = min(1.0, (px * px) / (pxNormal * pxNormal));
  vCol = col.rgb * col.a * uBright * areaFix;
  if (idx == uSel) {
    // 选中粒子：点放大到能容纳外圈细环；核心按原尺寸画（vCoreScale 把核心坐标缩回去）
    float pxRing = clamp(pxNormal * 1.7 + 12.0, 22.0, 260.0);
    vRing = 1.0;
    vCoreScale = pxNormal / pxRing;
    gl_PointSize = pxRing;
  } else {
    vRing = 0.0;
    vCoreScale = 1.0;
    gl_PointSize = pxNormal;
  }
}`;

// ---- 粒子点精灵：片元着色器 ----
// gl_PointCoord 在点内部是 0..1，映射到 [-1,1] 的圆盘上做径向亮度分布：
// 中心一个窄亮核 + 一圈柔和外晕，边缘淡出到 0（避免方形截断）
const FS_PARTICLE = `#version 300 es
precision highp float;
in vec3 vCol;
in float vRing;        // 1 = 选中粒子
in float vCoreScale;   // 选中粒子放大画环时，核心相对当前点半径的缩放
out vec4 o;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float d2 = dot(q, q);
  if (d2 > 1.0) discard;
  if (vRing > 0.5) {
    // 选中粒子：核心保持原本大小 + 外圈一圈青色细环
    float d = sqrt(d2);
    float dc2 = d2 / max(vCoreScale * vCoreScale, 1e-4);
    float dc = sqrt(dc2);
    float core = exp(-dc2 * 8.0);
    float halo = exp(-dc2 * 2.0) * 0.28;
    float prof = (core + halo) * smoothstep(1.0, 0.78, dc);
    float band = exp(-pow((d - 0.80) / 0.045, 2.0));
    o = vec4(vCol * prof + vec3(0.45, 0.82, 1.0) * band * 1.1, 1.0);
  } else {
    float d = sqrt(d2);
    float core = exp(-d2 * 8.0);
    float halo = exp(-d2 * 2.0) * 0.28;
    float prof = (core + halo) * smoothstep(1.0, 0.78, d);
    o = vec4(vCol * prof, 1.0);
  }
}`;

// ---- 世界空间拖尾：顶点着色器 ----
// 每帧对每个粒子的 K 个历史位置各画一个渐隐小点（gl_VertexID 同时编码粒子和年龄）
// 历史存在 trailTex 里（K 列，每列是某时刻的全部粒子位置），按写指针回绕取槽位
const VS_TRAIL = `#version 300 es
precision highp float;
precision highp int;
uniform mat4 uVP;
uniform sampler2D uTrail;  // 历史位置纹理：宽 = 槽位 × 粒子网格宽
uniform sampler2D uCol;
uniform sampler2D uVel;
uniform ivec2 uRes;        // 粒子网格尺寸
uniform float uFocal;
uniform float uSizeMul;
uniform float uBright;
uniform int uTrailLen;     // 历史槽位总数 K
uniform int uTrailCount;   // 本帧要画多少段历史
uniform int uWritePtr;     // 下一个要写入的槽位（最新点是 writePtr-1）
uniform int uN;            // 活跃粒子数
uniform float uBhMass;
out vec3 vCol;
out float vRing;           // 拖尾点永远不画选中环（保持 0）
out float vCoreScale;
void main() {
  int vid = gl_VertexID;
  int age = vid / uN;              // 0 = 最新，越大越旧
  int idx = vid - age * uN;        // 粒子编号
  ivec2 cell = ivec2(idx % uRes.x, idx / uRes.x);
  int slot = (uWritePtr - 1 - age + 2 * uTrailLen) % uTrailLen;
  ivec2 tp = ivec2(slot * uRes.x + cell.x, cell.y);
  vec4 pos = texelFetch(uTrail, tp, 0);
  float m = pos.w;
  if (m <= 0.0 || m > uBhMass || uTrailCount <= 0) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 1.0;
    vCol = vec3(0.0); vRing = 0.0; vCoreScale = 1.0;
    return;
  }
  vec4 clip = uVP * vec4(pos.xyz, 1.0);
  if (clip.w <= 0.001) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 1.0;
    vCol = vec3(0.0); vRing = 0.0; vCoreScale = 1.0;
    return;
  }
  gl_Position = clip;
  vec4 vel = texelFetch(uVel, cell, 0);
  vec4 col = texelFetch(uCol, cell, 0);
  float ageF = float(age) / float(uTrailCount);
  float alpha = pow(1.0 - ageF, 1.6) * 0.42;      // 越旧越暗
  float px = vel.w * uFocal * uSizeMul / clip.w * 0.55;   // 轨迹点比粒子本体略小
  float pxClamped = clamp(px, 1.2, 80.0);
  float areaFix = min(1.0, (px * px) / (pxClamped * pxClamped));
  vCol = col.rgb * col.a * uBright * alpha * areaFix;
  vRing = 0.0;
  vCoreScale = 1.0;
  gl_PointSize = pxClamped;
}`;

// ---- 黑洞后处理：屏幕空间引力透镜 + 光子环 + 吸积盘 ----
// 注意：这是近似，不是真光线追踪。透镜把背景像素沿径向偏移采样（偏折量 ∝ 1/r，弱场近似），
// 只扭曲已有画面，看不到被遮挡的背面。吸积盘是倾斜椭圆环 + 旋转条纹 + 多普勒增亮。
const FS_BLACKHOLE = `#version 300 es
precision highp float;
precision highp int;
in vec2 vUV;
out vec4 o;
uniform sampler2D uScene;
uniform sampler2D uPos;   // 粒子位置纹理（xyz + 质量）：按黑洞编号现取世界坐标
uniform ivec2 uGrid;      // 粒子网格尺寸（128×128）
uniform mat4 uVP;         // 视图投影矩阵：在 GPU 上把黑洞世界坐标投影到屏幕
uniform vec2 uRes;        // 渲染分辨率（像素）
uniform float uFocal;     // 焦距（像素）
uniform float uBhRadius;  // 黑洞阴影的世界半径
uniform int uBHIdx;       // 黑洞粒子编号（-1 表示当前没有黑洞）
uniform float uLensOn;    // 1 开透镜，0 关
uniform float uDiskOn;    // 1 开吸积盘，0 关
uniform float uTime;      // 时间（吸积盘条纹转动相位）
void main() {
  vec2 p = gl_FragCoord.xy;
  vec3 c = texture(uScene, vUV).rgb;
  vec3 base = c;
  // GPU 上现取黑洞位置并投影到屏幕：黑洞移动时透镜零延迟跟随（不需要 CPU 回读）
  bool hasBH = false;
  vec2 bh = vec2(0.0);
  float shadow = 0.0;
  if (uBHIdx >= 0) {
    ivec2 bp = ivec2(uBHIdx % uGrid.x, uBHIdx / uGrid.x);
    vec3 bpos = texelFetch(uPos, bp, 0).xyz;
    vec4 clip = uVP * vec4(bpos, 1.0);
    if (clip.w > 0.001) {
      vec2 ndc = clip.xy / clip.w;
      bh = (ndc * 0.5 + 0.5) * uRes;                    // 屏幕像素（原点左下，与 gl_FragCoord 一致）
      shadow = max(6.0, uBhRadius * uFocal / clip.w);   // 阴影屏幕半径 = 世界半径 × 焦距 / 深度
      hasBH = true;
    }
  }
  if (hasBH && shadow > 0.5) {
    vec2 d = p - bh;
    float r = length(d);
    if (uLensOn > 0.5) {
      if (r < shadow) {
        base = vec3(0.0);                                   // 事件视界：纯黑
      } else if (r < shadow * 7.0) {
        // 偏折量 ∝ 1/r：像素越靠近黑洞偏移越大；偏移方向沿径向
        float off = 2.4 * shadow * shadow / max(r, 1.0);
        vec2 uv2 = vUV + (d / r) * (off / uRes);
        uv2 = clamp(uv2, vec2(0.001), vec2(0.999));
        vec3 warped = texture(uScene, uv2).rgb;
        float k = smoothstep(shadow * 5.5, shadow * 7.0, r);   // 远处平滑过渡回原图
        base = mix(warped, c, k);
      }
      // 光子环：紧贴阴影边缘的一圈细亮边
      float rw = (r - shadow * 1.06) / (shadow * 0.042);
      float ring = exp(-rw * rw);
      base += vec3(1.0, 0.82, 0.55) * ring * 1.05;
    }
    if (uDiskOn > 0.5) {
      // 吸积盘：把 y 压扁成椭圆（模拟倾斜视角下的薄盘），按极坐标画径向分布 + 转动条纹
      vec2 q = p - bh;
      q.y /= 0.30;
      float rr = length(q);
      float rIn = shadow * 1.25;
      float rOut = shadow * 3.3;
      float rn = (rr - rIn) / (rOut - rIn);      // 0 = 内缘，1 = 外缘
      if (rn > 0.0 && rn < 1.0) {
        float ang = atan(q.y, q.x);
        float prof = smoothstep(0.0, 0.10, rn) * pow(1.0 - rn, 1.7);
        // 两组整数倍角的正弦叠加出螺旋条纹，随时间转动
        float sw = 0.70 + 0.30 * sin(ang * 6.0 + pow(rn, 0.55) * 9.0 - uTime * 2.2)
                        * sin(ang * 3.0 - uTime * 0.9 + rn * 6.0);
        // 多普勒增亮：靠近观察者的一侧更亮（亮斑缓慢绕圈）
        float dop = 1.0 + 0.55 * cos(ang - uTime * 0.12);
        // 颜色：内缘白热 → 橙 → 外缘暗红
        vec3 hot = mix(vec3(1.0, 0.92, 0.80), vec3(1.0, 0.50, 0.16), smoothstep(0.0, 0.7, rn));
        hot = mix(hot, vec3(0.45, 0.10, 0.03), smoothstep(0.7, 1.0, rn));
        base += hot * prof * sw * dop * 0.55;
      }
    }
  }
  o = vec4(base, 1.0);
}`;

// ---- GPU 拾取：1×1 全屏 pass，找出离光标最近且在命中阈值内的粒子 ----
// 输出 (粒子编号, 质量, 速度, 距原点距离)；没有命中时编号为 -1
// 这样悬停/点击只需要把 1 个纹素读回 CPU，不用把全部粒子位置拷回 CPU 再找
const FS_PICK = `#version 300 es
precision highp float;
precision highp int;
uniform mat4 uVP;
uniform sampler2D uPos;
uniform sampler2D uVel;
uniform ivec2 uRes;      // 粒子网格尺寸
uniform int uN;          // 活跃粒子数
uniform vec2 uView;      // 渲染分辨率（绘图缓冲像素）
uniform vec2 uCursor;    // 光标位置（绘图缓冲像素，原点左下，与 gl_FragCoord 一致）
uniform float uFocal;    // 焦距（像素）
uniform float uMinR;     // 命中阈值下限（像素）
uniform float uBhMass;   // 黑洞质量阈值
out vec4 o;
void main() {
  int best = -1;
  float bestD = 1e9;
  for (int i = 0; i < uN; i++) {
    ivec2 p = ivec2(i % uRes.x, i / uRes.x);
    vec4 pos = texelFetch(uPos, p, 0);
    float m = pos.w;
    if (m <= 0.0 || m > uBhMass) continue;
    vec4 clip = uVP * vec4(pos.xyz, 1.0);
    if (clip.w <= 0.001) continue;
    vec2 s = (clip.xy / clip.w * 0.5 + 0.5) * uView;   // 屏幕像素（原点左下）
    float d = distance(s, uCursor);
    vec4 vel = texelFetch(uVel, p, 0);
    float lim = max(uMinR, vel.w * uFocal / clip.w);   // 命中半径：至少阈值，大粒子按投影尺寸放宽
    if (d < lim && d < bestD) { bestD = d; best = i; }
  }
  if (best < 0) { o = vec4(-1.0, 0.0, 0.0, 0.0); return; }
  ivec2 bp = ivec2(best % uRes.x, best / uRes.x);
  vec4 bp4 = texelFetch(uPos, bp, 0);
  vec4 bv4 = texelFetch(uVel, bp, 0);
  o = vec4(float(best), bp4.w, length(bv4.xyz), length(bp4.xyz));
}`;

// ---- Bloom 1：亮部提取（软阈值）。只有超过阈值的亮部才参与辉光 ----
const FS_PREFILTER = `#version 300 es
precision highp float;
in vec2 vUV;
out vec4 o;
uniform sampler2D uTex;
uniform float uThreshold;
uniform float uKnee;
void main() {
  vec3 c = min(texture(uTex, vUV).rgb, vec3(24.0));   // 防超亮萤火虫
  float br = max(c.r, max(c.g, c.b));
  float soft = clamp(br - uThreshold + uKnee, 0.0, 2.0 * uKnee);
  soft = soft * soft / (4.0 * uKnee + 1e-4);
  float contrib = max(soft, br - uThreshold) / max(br, 1e-4);
  o = vec4(c * contrib, 1.0);
}`;

// ---- Bloom 2：4 点下采样（源图 2×2 缩一半）----
const FS_DOWN = `#version 300 es
precision highp float;
in vec2 vUV;
out vec4 o;
uniform sampler2D uTex;
uniform vec2 uTexel;   // 1 / 源纹理尺寸
void main() {
  vec3 c = texture(uTex, vUV + uTexel * vec2(-1.0, -1.0)).rgb
         + texture(uTex, vUV + uTexel * vec2( 1.0, -1.0)).rgb
         + texture(uTex, vUV + uTexel * vec2(-1.0,  1.0)).rgb
         + texture(uTex, vUV + uTexel * vec2( 1.0,  1.0)).rgb;
  o = vec4(c * 0.25, 1.0);
}`;

// ---- Bloom 3：上采样 + 叠加（9 点帐篷滤波模糊小图，再加回本级下采样图，逐级放大）----
const FS_UP = `#version 300 es
precision highp float;
in vec2 vUV;
out vec4 o;
uniform sampler2D uTex;    // 更小一级（已混合的上采样结果）
uniform sampler2D uBase;   // 本级下采样结果
uniform vec2 uTexel;       // 1 / uTex 的尺寸
void main() {
  vec3 s = vec3(0.0);
  float wsum = 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      float w = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0);
      s += texture(uTex, vUV + uTexel * vec2(float(x), float(y))).rgb * w;
      wsum += w;
    }
  }
  o = vec4(s / wsum + texture(uBase, vUV).rgb, 1.0);
}`;

// ---- 合成：场景 + 辉光 → 曝光 → ACES 色调映射 → 暗角 → gamma → 抖动 ----
const FS_COMPOSITE = `#version 300 es
precision highp float;
in vec2 vUV;
out vec4 o;
uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform float uBloomStrength;
uniform float uExposure;
uniform float uVignette;
float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
void main() {
  vec3 c = texture(uScene, vUV).rgb + texture(uBloom, vUV).rgb * uBloomStrength;
  c *= uExposure;
  // ACES 电影感色调映射（Narkowicz 拟合）：高光平滑滚落，不直接截白
  c = clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
  // 暗角
  vec2 q = vUV - 0.5;
  c *= clamp(1.0 - uVignette * dot(q, q) * 1.5, 0.0, 1.0);
  // gamma（近似 sRGB）
  c = pow(c, vec3(1.0 / 2.2));
  // 加一点抖动噪声，消除渐变色带
  c += (hash12(gl_FragCoord.xy) - 0.5) / 255.0;
  o = vec4(c, 1.0);
}`;

export const SHADERS = {
  VS_FULL, FS_KICK, FS_DRIFT, FS_FORCE, FS_TRAILCOPY, FS_ENERGY, FS_REDUCE,
  FS_SKY, VS_PARTICLE, FS_PARTICLE, VS_TRAIL, FS_BLACKHOLE, FS_PICK,
  FS_PREFILTER, FS_DOWN, FS_UP, FS_COMPOSITE,
};
