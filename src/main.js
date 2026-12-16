// 引力沙盘主程序：WebGL2 GPGPU 物理 + HDR 渲染管线 + 交互
// 结构：
//   1) 初始化 WebGL2 与全部着色器程序、纹理、帧缓冲
//   2) 物理步骤：蛙跳 kick-drift-kick（每一步 4 个全屏 pass）
//   3) 渲染管线：星空 → 拖尾/粒子 → 黑洞后处理 → Bloom → ACES 合成
//   4) 预设加载、放置天体、相机/鼠标/键盘交互
//   5) 主循环

import { OrbitCamera } from './camera.js';
import { SHADERS } from './shaders.js';
import { createProgram, createTexture2D, createFBO } from './gl.js';
import { PRESETS, DEFAULT_PRESET, TEX_W, TEX_H, MAXN, BH_MASS, BH_RADIUS } from './presets.js';

// ---------------- 全局常量 ----------------
const G = 1.0;                    // 引力常数（自定单位制）
const SOFTENING = 0.05;           // 基础软化长度 ε
const RADIUS_K = 0.3;             // 软化随粒子尺寸增大的系数：ε_ij = ε + RADIUS_K·(r_i + r_j)
const DT = 0.004;                 // 固定积分步长（蛙跳）
const DT_EULER = 0.016;           // 显式欧拉演示用的粗步长（4×基础步长，把误差放大到肉眼可见）
const SIM_SPEED = 0.48;           // 1 倍速时每秒推进的模拟时间（模拟单位/秒）
const TRAIL_K = 40;               // 拖尾历史槽位数
const TRAIL_INTERVAL = 0.012;     // 拖尾采样间隔（模拟时间）：每 0.012 模拟单位记录一格
const PLACE_BH_MASS = 100;        // 放置黑洞的质量（与潮汐预设里的黑洞一致）
const CAPTURE_R2 = 0.36;          // 黑洞捕获半径 0.6 的平方
const BLOOM_LEVELS = 5;           // Bloom 下采样级数
const BLOOM_THRESHOLD = 0.9;      // 辉光阈值
const BLOOM_KNEE = 0.5;           // 软阈值过渡宽度
const BLOOM_STRENGTH = 0.85;      // 辉光叠加强度
const EXPOSURE = 1.0;             // 曝光
const VIGNETTE = 0.32;            // 暗角强度

const $ = (id) => document.getElementById(id);

function fatal(msg) {
  const el = $('error');
  el.textContent = msg;
  el.classList.remove('hidden');
  throw new Error(msg);
}

// ---------------- 初始化 WebGL2 ----------------
const canvas = $('gl');
const gl = canvas.getContext('webgl2', {
  antialias: false, alpha: false, depth: false, stencil: false,
  powerPreference: 'high-performance',
});
if (!gl) fatal('当前浏览器不支持 WebGL2。请使用新版 Chrome / Edge / Firefox 打开。');
if (!gl.getExtension('EXT_color_buffer_float')) {
  fatal('当前显卡/浏览器不支持浮点渲染（EXT_color_buffer_float 扩展），无法运行 GPGPU 物理与 HDR 管线。');
}

// 编译所有着色器程序（任一失败都会弹出错误信息）
let P = {};
try {
  P.kick = createProgram(gl, SHADERS.VS_FULL, SHADERS.FS_KICK, 'kick');
  P.drift = createProgram(gl, SHADERS.VS_FULL, SHADERS.FS_DRIFT, 'drift');
  P.force = createProgram(gl, SHADERS.VS_FULL, SHADERS.FS_FORCE, 'force');
  P.trailCopy = createProgram(gl, SHADERS.VS_FULL, SHADERS.FS_TRAILCOPY, 'trailCopy');
  P.energy = createProgram(gl, SHADERS.VS_FULL, SHADERS.FS_ENERGY, 'energy');
  P.reduce = createProgram(gl, SHADERS.VS_FULL, SHADERS.FS_REDUCE, 'reduce');
  P.sky = createProgram(gl, SHADERS.VS_FULL, SHADERS.FS_SKY, 'sky');
  P.particle = createProgram(gl, SHADERS.VS_PARTICLE, SHADERS.FS_PARTICLE, 'particle');
  P.trail = createProgram(gl, SHADERS.VS_TRAIL, SHADERS.FS_PARTICLE, 'trail');
  P.blackhole = createProgram(gl, SHADERS.VS_FULL, SHADERS.FS_BLACKHOLE, 'blackhole');
  P.pick = createProgram(gl, SHADERS.VS_FULL, SHADERS.FS_PICK, 'pick');
  P.prefilter = createProgram(gl, SHADERS.VS_FULL, SHADERS.FS_PREFILTER, 'prefilter');
  P.down = createProgram(gl, SHADERS.VS_FULL, SHADERS.FS_DOWN, 'down');
  P.up = createProgram(gl, SHADERS.VS_FULL, SHADERS.FS_UP, 'up');
  P.composite = createProgram(gl, SHADERS.VS_FULL, SHADERS.FS_COMPOSITE, 'composite');
} catch (e) {
  fatal(String(e.message || e));
}

// 全屏四边形（TRIANGLE_STRIP 4 个顶点）：所有全屏 pass 共用
const quadVAO = gl.createVertexArray();
{
  gl.bindVertexArray(quadVAO);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
}
// 粒子/拖尾画点用的空 VAO：顶点数据全靠 gl_VertexID 从纹理取
const emptyVAO = gl.createVertexArray();

// ---------------- 物理纹理（RGBA32F，纹素精确读取）----------------
const makeFloatTex = (w, h) =>
  createTexture2D(gl, w, h, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST);
const makeFloatPair = () => {
  const tex = [makeFloatTex(TEX_W, TEX_H), makeFloatTex(TEX_W, TEX_H)];
  return { tex, fbo: tex.map((t) => createFBO(gl, t)) };
};

const posT = makeFloatPair();     // 位置 xyz + 质量
const velT = makeFloatPair();     // 速度 xyz + 渲染半径
const accT = makeFloatPair();     // 加速度 xyz + 死亡标记
const colTex = makeFloatTex(TEX_W, TEX_H);
const colFBO = createFBO(gl, colTex);
let curPos = 0, curVel = 0, curAcc = 0;   // 当前状态在 ping-pong 对里的下标

// 拖尾历史纹理：宽 = 槽位数 × 粒子网格宽，高 = 粒子网格高
const trailTex = makeFloatTex(TEX_W * TRAIL_K, TEX_H);
const trailFBO = createFBO(gl, trailTex);
let trailWrite = 0;      // 下一个要写入的槽位
let trailFilled = 0;     // 重置后已写入多少帧历史（防止读到旧槽）
let trailAcc = 0;        // 距上次拖尾采样累计的模拟时间
let eulerAcc = 0;        // 欧拉模式的步长累加器

// 能量归约链：128→64→…→1 的逐级 2×2 求和纹理
const energyLevels = [];
for (let s = TEX_W; ; s >>= 1) {
  const tex = makeFloatTex(s, s);
  energyLevels.push({ tex, fbo: createFBO(gl, tex), size: s });
  if (s === 1) break;
}

// ---------------- HDR 渲染目标（随窗口尺寸重建）----------------
const makeHDRTex = (w, h) =>
  createTexture2D(gl, w, h, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, gl.LINEAR);

let RT = null;
function createRenderTargets(W, H) {
  const mk = (w, h) => {
    const tex = makeHDRTex(w, h);
    return { tex, fbo: createFBO(gl, tex), w, h };
  };
  const scene = mk(W, H);   // 场景渲染缓冲（HDR 线性色）
  const lens = mk(W, H);    // 黑洞后处理输出
  const down = [];
  for (let i = 0; i < BLOOM_LEVELS; i++) {
    down.push(mk(Math.max(1, W >> (i + 1)), Math.max(1, H >> (i + 1))));
  }
  const up = [];
  for (let i = 0; i < BLOOM_LEVELS - 1; i++) {
    up.push(mk(Math.max(1, W >> (i + 1)), Math.max(1, H >> (i + 1))));
  }
  return { W, H, scene, lens, down, up };
}
function destroyRenderTargets(rt) {
  const all = [rt.scene, rt.lens, ...rt.down, ...rt.up];
  for (const t of all) { gl.deleteFramebuffer(t.fbo); gl.deleteTexture(t.tex); }
}
// 1×1 黑纹理：关闭辉光时当占位输入用
const blackTex = createTexture2D(gl, 1, 1, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.NEAREST, new Uint8Array([0, 0, 0, 255]));

// ---------------- 拾取 / 读回的小缓冲 ----------------
// 都只有 1 个纹素（16 字节），同步读回开销极小，也不会像"把全部粒子读回 CPU"那样造成大停顿
const pickTex = makeFloatTex(1, 1);        // GPU 拾取结果纹理（1×1）
const pickFBO = createFBO(gl, pickTex);
const pickBuf = new Float32Array(4);       // 拾取结果：编号、质量、速度、距原点距离
const energyBuf = new Float32Array(4);     // 总能量读回目标
const selBuf = new Float32Array(4);        // 选中粒子位置读回目标

// ---------------- 运行时状态 ----------------
const camera = new OrbitCamera(45);
const S = {
  presetIdx: DEFAULT_PRESET,
  n: 0,                                  // 当前活跃粒子数
  settings: {
    time: 1.0, bright: 1.6, size: 1.0, trail: 0.85, placeMass: 1.0,
    bloom: true, lens: true, disk: true, paused: false,
    placeMode: false,          // 放置模式：打开后左键拖拽 = 发射天体（不打开时用 Shift+拖拽）
    placeType: 'star',         // 放置类型：'star' 普通天体（质量走滑块）/ 'bh' 黑洞（质量固定 100）
    integrator: 'leapfrog',    // 积分器：leapfrog 蛙跳（稳定）/ euler 显式欧拉（能量漂移演示）
  },
  frame: 0,
  simTime: 0,
  focalPx: 1000,                         // 焦距（绘图缓冲像素）：0.5×高 / tan(fov/2)
  bhIdx: -1,                             // 当前黑洞的粒子编号（-1 表示没有黑洞；全场最多 1 个）
  defaultCamera: { yaw: 0.4, pitch: 0.3, distance: 10 },
  energy: NaN,
  e0: NaN,                               // 本次加载后的初始总能量（算 ΔE% 用）
  energyInit: false,
  fps: 60,
  cssW: 1, cssH: 1,
  viewShiftCur: 0,                       // 当前投影横向偏移（平滑过渡到目标值）
  viewShiftInit: false,
  drag: { mode: null, startX: 0, startY: 0, lastX: 0, lastY: 0, moved: 0, startWorld: null },
  mouseX: 0, mouseY: 0, mouseInside: false,
  hoverDirty: false,                     // 鼠标动过、需要重新做一次 GPU 拾取
  hoverPick: null,                       // 最近一次悬停拾取结果 { idx, mass, speed, dist }
  lastHoverPickAt: 0,
  selected: -1,                          // 选中的粒子编号（-1 无）
};

// ---------------- 纹理绑定与全屏绘制小工具 ----------------
// 把纹理绑到指定纹理单元，并把对应 uniform 设成这个单元号
function bindTex(pr, name, unit, tex) {
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.uniform1i(pr.u[name], unit);
}

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(4, Math.floor(canvas.clientWidth * dpr));
  const h = Math.max(4, Math.floor(canvas.clientHeight * dpr));
  if (!RT || canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    if (RT) destroyRenderTargets(RT);
    RT = createRenderTargets(w, h);
  }
  S.cssW = canvas.clientWidth;
  S.cssH = canvas.clientHeight;
  S.focalPx = 0.5 * h / Math.tan(camera.fov / 2);
}

// ---------------- 物理 ----------------
// 引力 pass：输入当前 pos，输出每个粒子的加速度（以及黑洞吞噬死亡标记）
function forcePass(targetAccIdx) {
  const pr = P.force;
  gl.bindFramebuffer(gl.FRAMEBUFFER, accT.fbo[targetAccIdx]);
  gl.viewport(0, 0, TEX_W, TEX_H);
  gl.useProgram(pr.prog);
  bindTex(pr, 'uPos', 0, posT.tex[curPos]);
  bindTex(pr, 'uVel', 1, velT.tex[curVel]);
  gl.uniform2i(pr.u.uRes, TEX_W, TEX_H);
  gl.uniform1i(pr.u.uN, S.n);
  gl.uniform1f(pr.u.uG, G);
  gl.uniform1f(pr.u.uSoft, SOFTENING);
  gl.uniform1f(pr.u.uRadiusK, RADIUS_K);
  gl.uniform1f(pr.u.uBhMass, BH_MASS);
  gl.uniform1f(pr.u.uCapture2, CAPTURE_R2);
  gl.bindVertexArray(quadVAO);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.bindVertexArray(null);
}

// 踢：v += a * h（h 是半步长或整步长；踢完交换速度缓冲）
function kickPass(h) {
  const pr = P.kick;
  gl.bindFramebuffer(gl.FRAMEBUFFER, velT.fbo[1 - curVel]);
  gl.viewport(0, 0, TEX_W, TEX_H);
  gl.useProgram(pr.prog);
  bindTex(pr, 'uVel', 0, velT.tex[curVel]);
  bindTex(pr, 'uAcc', 1, accT.tex[curAcc]);
  bindTex(pr, 'uPos', 2, posT.tex[curPos]);
  gl.uniform1f(pr.u.uHalfDt, h);
  gl.bindVertexArray(quadVAO);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.bindVertexArray(null);
  curVel = 1 - curVel;
}

// 漂：x += v * dt（顺便执行上一轮 force 打上的死亡标记；漂完交换位置缓冲）
function driftPass(dt) {
  const pr = P.drift;
  gl.bindFramebuffer(gl.FRAMEBUFFER, posT.fbo[1 - curPos]);
  gl.viewport(0, 0, TEX_W, TEX_H);
  gl.useProgram(pr.prog);
  bindTex(pr, 'uPos', 0, posT.tex[curPos]);
  bindTex(pr, 'uVel', 1, velT.tex[curVel]);
  bindTex(pr, 'uAcc', 2, accT.tex[curAcc]);
  gl.uniform1f(pr.u.uDt, dt);
  gl.bindVertexArray(quadVAO);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.bindVertexArray(null);
  curPos = 1 - curPos;
}

// 一个蛙跳（速度 Verlet / kick-drift-kick）子步：能量误差有界，长期稳定
function stepPhysics(dt) {
  kickPass(dt * 0.5);
  driftPass(dt);
  forcePass(1 - curAcc);
  curAcc = 1 - curAcc;
  kickPass(dt * 0.5);
  S.simTime += dt;
}

// 一个显式欧拉子步（对比用）：x' = x + v·dt，v' = v + a·dt，两者都用旧值
// 一阶精度、能量只增不减 → 轨道螺旋外飞，用来现场演示"为什么要蛙跳"
function stepEuler(dt) {
  driftPass(dt);          // 用旧速度推位置
  kickPass(dt);           // 用旧加速度更新速度（整步）
  forcePass(1 - curAcc);  // 新位置的力，供下一子步用
  curAcc = 1 - curAcc;
  S.simTime += dt;
}

// 把当前 pos 拷进 trailTex 的当前槽位（用视口子区域只写这一列）
function recordTrail() {
  const pr = P.trailCopy;
  gl.bindFramebuffer(gl.FRAMEBUFFER, trailFBO);
  gl.viewport(trailWrite * TEX_W, 0, TEX_W, TEX_H);
  gl.useProgram(pr.prog);
  bindTex(pr, 'uPos', 0, posT.tex[curPos]);
  gl.uniform2i(pr.u.uRes, TEX_W, TEX_H);
  gl.bindVertexArray(quadVAO);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.bindVertexArray(null);
  trailWrite = (trailWrite + 1) % TRAIL_K;
  trailFilled = Math.min(trailFilled + 1, TRAIL_K);
}

// 总能量统计：逐粒子能量 → 逐级 2×2 求和 → 读回 1 像素
function computeEnergy() {
  let pr = P.energy;
  gl.bindFramebuffer(gl.FRAMEBUFFER, energyLevels[0].fbo);
  gl.viewport(0, 0, TEX_W, TEX_H);
  gl.useProgram(pr.prog);
  bindTex(pr, 'uPos', 0, posT.tex[curPos]);
  bindTex(pr, 'uVel', 1, velT.tex[curVel]);
  gl.uniform2i(pr.u.uRes, TEX_W, TEX_H);
  gl.uniform1i(pr.u.uN, S.n);
  gl.uniform1f(pr.u.uG, G);
  gl.uniform1f(pr.u.uSoft, SOFTENING);
  gl.uniform1f(pr.u.uRadiusK, RADIUS_K);
  gl.bindVertexArray(quadVAO);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

  pr = P.reduce;
  for (let i = 1; i < energyLevels.length; i++) {
    const src = energyLevels[i - 1], dst = energyLevels[i];
    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
    gl.viewport(0, 0, dst.size, dst.size);
    gl.useProgram(pr.prog);
    bindTex(pr, 'uSrc', 0, src.tex);
    gl.bindVertexArray(quadVAO);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
  gl.bindVertexArray(null);

  const last = energyLevels[energyLevels.length - 1];
  // 读回 1 像素的总能量（16 字节，开销很小）
  gl.bindFramebuffer(gl.FRAMEBUFFER, last.fbo);
  gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, energyBuf);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  S.energy = energyBuf[0];
  if (!S.energyInit) { S.e0 = S.energy; S.energyInit = true; }
}

// 同步读取单个粒子的位置+质量（只读 1 个纹素 = 16 字节，开销很小）
function readParticleTexel(idx, out) {
  const tx = idx % TEX_W, ty = Math.floor(idx / TEX_W);
  gl.bindFramebuffer(gl.FRAMEBUFFER, posT.fbo[curPos]);
  gl.readPixels(tx, ty, 1, 1, gl.RGBA, gl.FLOAT, out);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}

// GPU 拾取：跑一遍 1×1 的拾取着色器（每个粒子都投影到屏幕、算离光标的距离），
// 只把结果那 1 个纹素读回 CPU——比把全部粒子位置读回 CPU 再用 JS 找更便宜、数据也更新鲜
function gpuPick(cssX, cssY) {
  const sx = canvas.width / S.cssW;
  const bx = cssX * sx;
  const by = (S.cssH - cssY) * (canvas.height / S.cssH);   // 翻成"原点左下"，与着色器一致
  const pr = P.pick;
  gl.bindFramebuffer(gl.FRAMEBUFFER, pickFBO);
  gl.viewport(0, 0, 1, 1);
  gl.useProgram(pr.prog);
  gl.uniformMatrix4fv(pr.u.uVP, false, camera.viewProj);
  bindTex(pr, 'uPos', 0, posT.tex[curPos]);
  bindTex(pr, 'uVel', 1, velT.tex[curVel]);
  gl.uniform2i(pr.u.uRes, TEX_W, TEX_H);
  gl.uniform1i(pr.u.uN, S.n);
  gl.uniform2f(pr.u.uView, canvas.width, canvas.height);
  gl.uniform2f(pr.u.uCursor, bx, by);
  gl.uniform1f(pr.u.uFocal, S.focalPx);
  gl.uniform1f(pr.u.uMinR, 12.0 * sx);
  gl.uniform1f(pr.u.uBhMass, BH_MASS);
  gl.bindVertexArray(quadVAO);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.bindVertexArray(null);
  gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, pickBuf);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  const idx = Math.round(pickBuf[0]);
  if (idx < 0) return null;
  return { idx, mass: pickBuf[1], speed: pickBuf[2], dist: pickBuf[3] };
}

// ---------------- 预设加载 ----------------
function uploadData(tex, data) {
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, TEX_W, TEX_H, 0, gl.RGBA, gl.FLOAT, data);
  gl.bindTexture(gl.TEXTURE_2D, null);
}

function loadPreset(idx, snapCamera = false) {
  idx = ((idx % PRESETS.length) + PRESETS.length) % PRESETS.length;
  const data = PRESETS[idx].build();

  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  uploadData(posT.tex[0], data.pos);
  uploadData(velT.tex[0], data.vel);
  uploadData(colTex, data.col);
  curPos = 0; curVel = 0; curAcc = 0;

  S.n = data.count;
  S.presetIdx = idx;
  S.simTime = 0;
  S.bhIdx = (typeof data.bhIndex === 'number' && data.bhIndex >= 0) ? data.bhIndex : -1;
  S.defaultCamera = { ...data.camera };
  S.selected = -1;
  S.energy = NaN;
  S.e0 = NaN;
  S.energyInit = false;
  S.hoverPick = null;
  S.hoverDirty = false;
  trailWrite = 0;
  trailFilled = 0;
  trailAcc = 0;
  eulerAcc = 0;
  // 正在拖拽发射天体时切了预设：取消这次拖拽，防止松开时落在旧平面上
  if (S.drag.mode === 'place') {
    S.drag.mode = null;
    S.drag.startWorld = null;
    hideArrow();
  }
  // 每个预设自带推荐时间流速：切换时自动套用（滑块仍可手动改）
  if (typeof data.time === 'number') {
    S.settings.time = data.time;
    $('s-time').value = String(data.time);
    $('v-time').textContent = data.time.toFixed(2);
  }

  // 初始加速度（加载后先算一遍力，否则第一次 kick 没加速度可用）
  forcePass(0);
  curAcc = 0;

  // 相机：首次加载直接跳到预设机位；切换预设时平滑运镜过去
  const aspect = canvas.width / canvas.height;
  if (snapCamera) camera.snapPose(data.camera, aspect);
  else camera.setPose(data.camera);

  updatePresetButtons();
  refreshPlaceTypeUI();
  $('hud-scene').textContent = PRESETS[idx].name;
  $('hud-e').textContent = '—';
  $('hud-de').textContent = '';
  hideTooltip();
}

// ---------------- 渲染 ----------------
function drawTrailsAndParticles(vp) {
  const st = S.settings;

  // 拖尾：世界空间历史重投影，越旧越暗；画多少段由"拖尾"滑块决定
  const tc = Math.min(trailFilled, Math.round(TRAIL_K * st.trail));
  if (tc > 0 && S.n > 0) {
    const pr = P.trail;
    gl.useProgram(pr.prog);
    gl.uniformMatrix4fv(pr.u.uVP, false, vp);
    bindTex(pr, 'uTrail', 0, trailTex);
    bindTex(pr, 'uCol', 1, colTex);
    bindTex(pr, 'uVel', 2, velT.tex[curVel]);
    gl.uniform2i(pr.u.uRes, TEX_W, TEX_H);
    gl.uniform1f(pr.u.uFocal, S.focalPx);
    gl.uniform1f(pr.u.uSizeMul, st.size);
    gl.uniform1f(pr.u.uBright, st.bright);
    gl.uniform1i(pr.u.uTrailLen, TRAIL_K);
    gl.uniform1i(pr.u.uTrailCount, tc);
    gl.uniform1i(pr.u.uWritePtr, trailWrite);
    gl.uniform1i(pr.u.uN, S.n);
    gl.uniform1f(pr.u.uBhMass, BH_MASS);
    gl.bindVertexArray(emptyVAO);
    gl.drawArrays(gl.POINTS, 0, S.n * tc);
  }

  // 粒子本体：每个粒子一个点精灵
  if (S.n > 0) {
    const pr = P.particle;
    gl.useProgram(pr.prog);
    gl.uniformMatrix4fv(pr.u.uVP, false, vp);
    bindTex(pr, 'uPos', 0, posT.tex[curPos]);
    bindTex(pr, 'uVel', 1, velT.tex[curVel]);
    bindTex(pr, 'uCol', 2, colTex);
    gl.uniform2i(pr.u.uRes, TEX_W, TEX_H);
    gl.uniform1f(pr.u.uFocal, S.focalPx);
    gl.uniform1f(pr.u.uSizeMul, st.size);
    gl.uniform1f(pr.u.uBright, st.bright);
    gl.uniform1f(pr.u.uBhMass, BH_MASS);
    gl.uniform1i(pr.u.uSel, S.selected);   // 选中的粒子画外圈细环
    gl.bindVertexArray(emptyVAO);
    gl.drawArrays(gl.POINTS, 0, S.n);
  }
  gl.bindVertexArray(null);
}

function render() {
  const W = RT.W, H = RT.H;
  const vp = camera.viewProj;
  const st = S.settings;

  // ---- 1) 场景渲染到 HDR 缓冲：星空打底，再叠加拖尾与粒子 ----
  gl.bindFramebuffer(gl.FRAMEBUFFER, RT.scene.fbo);
  gl.viewport(0, 0, W, H);
  gl.disable(gl.BLEND);

  let pr = P.sky;
  gl.useProgram(pr.prog);
  gl.uniform3fv(pr.u.uRight, camera.right);
  gl.uniform3fv(pr.u.uUp, camera.up);
  gl.uniform3fv(pr.u.uFwd, camera.fwd);
  gl.uniform1f(pr.u.uTanHalf, Math.tan(camera.fov / 2));
  gl.uniform1f(pr.u.uAspect, W / H);
  gl.uniform1f(pr.u.uShift, camera.viewShift);
  gl.bindVertexArray(quadVAO);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE);      // 加色混合：粒子越叠越亮
  drawTrailsAndParticles(vp);
  gl.disable(gl.BLEND);

  // ---- 2) 黑洞后处理（透镜 + 吸积盘）----
  // 把黑洞的粒子编号交给着色器，由 GPU 从位置纹理现取世界坐标并投影——黑洞移动时透镜零延迟跟随
  let src = RT.scene;
  if (S.bhIdx >= 0 && (st.lens || st.disk)) {
    pr = P.blackhole;
    gl.bindFramebuffer(gl.FRAMEBUFFER, RT.lens.fbo);
    gl.viewport(0, 0, W, H);
    gl.useProgram(pr.prog);
    bindTex(pr, 'uScene', 0, RT.scene.tex);
    bindTex(pr, 'uPos', 1, posT.tex[curPos]);
    gl.uniform2i(pr.u.uGrid, TEX_W, TEX_H);
    gl.uniformMatrix4fv(pr.u.uVP, false, vp);
    gl.uniform2f(pr.u.uRes, W, H);
    gl.uniform1f(pr.u.uFocal, S.focalPx);
    gl.uniform1f(pr.u.uBhRadius, BH_RADIUS);
    gl.uniform1i(pr.u.uBHIdx, S.bhIdx);
    gl.uniform1f(pr.u.uLensOn, st.lens ? 1 : 0);
    gl.uniform1f(pr.u.uDiskOn, st.disk ? 1 : 0);
    gl.uniform1f(pr.u.uTime, S.simTime);
    gl.bindVertexArray(quadVAO);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    src = RT.lens;
  }

  // ---- 3) Bloom 辉光链 ----
  let bloomTex = blackTex;
  if (st.bloom) {
    // 3a 亮部提取 → down[0]
    pr = P.prefilter;
    gl.bindFramebuffer(gl.FRAMEBUFFER, RT.down[0].fbo);
    gl.viewport(0, 0, RT.down[0].w, RT.down[0].h);
    gl.useProgram(pr.prog);
    bindTex(pr, 'uTex', 0, src.tex);
    gl.uniform1f(pr.u.uThreshold, BLOOM_THRESHOLD);
    gl.uniform1f(pr.u.uKnee, BLOOM_KNEE);
    gl.bindVertexArray(quadVAO);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // 3b 逐级下采样
    pr = P.down;
    for (let i = 1; i < BLOOM_LEVELS; i++) {
      const s = RT.down[i - 1], d = RT.down[i];
      gl.bindFramebuffer(gl.FRAMEBUFFER, d.fbo);
      gl.viewport(0, 0, d.w, d.h);
      gl.useProgram(pr.prog);
      bindTex(pr, 'uTex', 0, s.tex);
      gl.uniform2f(pr.u.uTexel, 1 / s.w, 1 / s.h);
      gl.bindVertexArray(quadVAO);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    // 3c 从最小一级逐级上采样并叠回本级下采样图
    pr = P.up;
    for (let i = BLOOM_LEVELS - 2; i >= 0; i--) {
      const low = (i === BLOOM_LEVELS - 2) ? RT.down[BLOOM_LEVELS - 1] : RT.up[i + 1];
      const dst = RT.up[i];
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
      gl.viewport(0, 0, dst.w, dst.h);
      gl.useProgram(pr.prog);
      bindTex(pr, 'uTex', 0, low.tex);
      bindTex(pr, 'uBase', 1, RT.down[i].tex);
      gl.uniform2f(pr.u.uTexel, 1 / low.w, 1 / low.h);
      gl.bindVertexArray(quadVAO);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    bloomTex = RT.up[0].tex;
  }

  // ---- 4) 合成到屏幕：场景 + 辉光 → ACES 色调映射 → 暗角 → gamma ----
  pr = P.composite;
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.useProgram(pr.prog);
  bindTex(pr, 'uScene', 0, src.tex);
  bindTex(pr, 'uBloom', 1, bloomTex);
  gl.uniform1f(pr.u.uBloomStrength, st.bloom ? BLOOM_STRENGTH : 0);
  gl.uniform1f(pr.u.uExposure, EXPOSURE);
  gl.uniform1f(pr.u.uVignette, VIGNETTE);
  gl.bindVertexArray(quadVAO);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.bindVertexArray(null);
}

// ---------------- 放置天体 ----------------
// 往某张浮点纹理的 (x, y) 纹素写 1 个粒子（texSubImage2D 只更新这一格）
function texSub(tex, x, y, data) {
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, 1, 1, gl.RGBA, gl.FLOAT, data);
  gl.bindTexture(gl.TEXTURE_2D, null);
}

function placeParticle(pos, vel, mass) {
  if (S.n >= MAXN) return;
  const idx = S.n;
  const tx = idx % TEX_W, ty = Math.floor(idx / TEX_W);
  // 渲染半径随质量的立方根增大；颜色按质量从暖橙过渡到冷白（大质量更"热"）
  const radius = 0.08 + 0.11 * Math.cbrt(mass);
  const t = Math.min(1, Math.max(0, Math.log10(Math.max(mass, 0.1)) / Math.log10(20)));
  const cr = 1.00 * (1 - t) + 0.70 * t;
  const cg = 0.62 * (1 - t) + 0.84 * t;
  const cb = 0.30 * (1 - t) + 1.00 * t;
  const p4 = new Float32Array([pos[0], pos[1], pos[2], mass]);
  const v4 = new Float32Array([vel[0], vel[1], vel[2], radius]);
  const c4 = new Float32Array([cr, cg, cb, 1.35]);
  const a4 = new Float32Array([0, 0, 0, 0]);

  gl.bindFramebuffer(gl.FRAMEBUFFER, null);   // 解除帧缓冲绑定，才能往它的纹理写子区域
  texSub(posT.tex[curPos], tx, ty, p4);
  texSub(velT.tex[curVel], tx, ty, v4);
  texSub(colTex, tx, ty, c4);
  texSub(accT.tex[curAcc], tx, ty, a4);
  S.n += 1;
}

// 放置一个黑洞（质量固定 100、半径 BH_RADIUS）：和普通天体用同一套粒子存储，
// 质量 > 80 会让力着色器开启吞噬、渲染跳过普通点、后处理按编号取它画透镜与吸积盘
function placeBlackHole(pos, vel) {
  if (S.n >= MAXN || S.bhIdx >= 0) return false;   // 全场最多 1 个黑洞
  const idx = S.n;
  const tx = idx % TEX_W, ty = Math.floor(idx / TEX_W);
  const p4 = new Float32Array([pos[0], pos[1], pos[2], PLACE_BH_MASS]);
  const v4 = new Float32Array([vel[0], vel[1], vel[2], BH_RADIUS]);
  const c4 = new Float32Array([0, 0, 0, 0]);       // 黑洞本体不画成粒子（颜色/亮度无意义）
  const a4 = new Float32Array([0, 0, 0, 0]);

  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  texSub(posT.tex[curPos], tx, ty, p4);
  texSub(velT.tex[curVel], tx, ty, v4);
  texSub(colTex, tx, ty, c4);
  texSub(accT.tex[curAcc], tx, ty, a4);
  S.n += 1;
  S.bhIdx = idx;
  refreshPlaceTypeUI();
  return true;
}

// 放置类型（天体 / 黑洞）界面刷新：已有黑洞时"黑洞"选项置灰并自动切回天体（全场最多 1 个）
function refreshPlaceTypeUI() {
  const starBtn = $('t-star'), bhBtn = $('t-bh');
  const hasBH = S.bhIdx >= 0;
  if (hasBH && S.settings.placeType === 'bh') S.settings.placeType = 'star';
  starBtn.classList.toggle('on', S.settings.placeType === 'star');
  bhBtn.classList.toggle('on', S.settings.placeType === 'bh');
  bhBtn.disabled = hasBH;
  bhBtn.textContent = hasBH ? '黑洞：已有' : '放置：黑洞';
  bhBtn.title = hasBH ? '全场最多 1 个黑洞（当前场景已有）' : '';
}

// ---------------- 拖拽箭头（SVG 叠加层）----------------
const overlayEl = $('overlay');
const arrowLine = $('arrow-line');
const arrowStart = $('arrow-start');
const arrowHead = $('arrow-head');

function showArrow(x0, y0, x1, y1) {
  overlayEl.classList.add('show');
  arrowStart.setAttribute('cx', x0);
  arrowStart.setAttribute('cy', y0);
  arrowLine.setAttribute('x1', x0);
  arrowLine.setAttribute('y1', y0);
  arrowLine.setAttribute('x2', x1);
  arrowLine.setAttribute('y2', y1);
  const ang = Math.atan2(y1 - y0, x1 - x0);
  const len = Math.hypot(x1 - x0, y1 - y0);
  const size = Math.min(16, Math.max(8, len * 0.25));
  const p1 = [x1 + size * Math.cos(ang + 2.6), y1 + size * Math.sin(ang + 2.6)];
  const p2 = [x1 + size * Math.cos(ang - 2.6), y1 + size * Math.sin(ang - 2.6)];
  arrowHead.setAttribute('points', `${x1},${y1} ${p1[0]},${p1[1]} ${p2[0]},${p2[1]}`);
}
function hideArrow() { overlayEl.classList.remove('show'); }

// ---------------- 悬停提示与拾取 ----------------
const tooltipEl = $('tooltip');
function hideTooltip() { tooltipEl.style.display = 'none'; }

// 根据 GPU 拾取结果更新悬停提示（DOM 标签）
function renderTooltip() {
  const h = S.hoverPick;
  if (!h) { hideTooltip(); return; }
  tooltipEl.innerHTML =
    `<b>${h.mass > BH_MASS ? '黑洞' : '天体'} #${h.idx}</b><br>` +
    `<span class="tl">质量</span>${h.mass.toFixed(3)}<br>` +
    `<span class="tl">速度</span>${h.speed.toFixed(3)}<br>` +
    `<span class="tl">距原点</span>${h.dist.toFixed(2)}`;
  tooltipEl.style.display = 'block';
  const tw = tooltipEl.offsetWidth, th = tooltipEl.offsetHeight;
  let tx = S.mouseX + 16, ty = S.mouseY + 16;
  if (tx + tw > window.innerWidth - 8) tx = S.mouseX - tw - 12;
  if (ty + th > window.innerHeight - 8) ty = S.mouseY - th - 12;
  tooltipEl.style.left = tx + 'px';
  tooltipEl.style.top = ty + 'px';
}

// 点击拾取：光标下有粒子就选中它，否则取消选中
function pickAt(cssX, cssY) {
  const r = gpuPick(cssX, cssY);
  S.selected = r ? r.idx : -1;
}

// 选中跟随：读回选中粒子的位置（只读 1 个纹素 = 16 字节）
function updateSelection() {
  if (S.selected < 0) return;
  if (S.selected >= S.n) { S.selected = -1; return; }
  readParticleTexel(S.selected, selBuf);
  if (selBuf[3] <= 0) { S.selected = -1; return; }   // 被黑洞吞了
  camera.tTarget = [selBuf[0], selBuf[1], selBuf[2]];
}

// ---------------- 鼠标交互 ----------------
function localPos(e) {
  const r = canvas.getBoundingClientRect();
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}

function beginPlace(x, y) {
  S.drag.mode = 'place';
  S.drag.startX = x;
  S.drag.startY = y;
  // 起点投到"过注视点、面向相机的平面"上，得到世界坐标落点
  S.drag.startWorld = camera.screenToPlane(x, y, S.cssW, S.cssH);
  showArrow(x, y, x, y);
}

function finishPlace(x, y) {
  const startW = S.drag.startWorld;
  hideArrow();
  if (!startW) return;
  // 终点也投到同一平面，位置差 × 系数 = 初速度（拖得越长速度越大）
  const endW = camera.screenToPlane(x, y, S.cssW, S.cssH);
  let vx = 0, vy = 0, vz = 0;
  if (Math.hypot(x - S.drag.startX, y - S.drag.startY) >= 5) {
    const k = 0.55;
    vx = (endW[0] - startW[0]) * k;
    vy = (endW[1] - startW[1]) * k;
    vz = (endW[2] - startW[2]) * k;
  }
  if (S.settings.placeType === 'bh') {
    placeBlackHole(startW, [vx, vy, vz]);
  } else {
    placeParticle(startW, [vx, vy, vz], S.settings.placeMass);
  }
}

canvas.addEventListener('contextmenu', (e) => e.preventDefault());
// Alt + 左键拖拽平移时拦一下浏览器默认动作
canvas.addEventListener('mousedown', (e) => {
  if (e.altKey && e.button === 0) e.preventDefault();
});

canvas.addEventListener('pointerdown', (e) => {
  const p = localPos(e);
  S.mouseX = p.x; S.mouseY = p.y;
  S.mouseInside = true;
  S.hoverDirty = false;
  if (e.button === 0) {
    if (e.altKey) {
      // Alt + 左键拖拽 = 平移（右键拖拽会和浏览器鼠标手势冲突，所以不用右键）
      e.preventDefault();
      S.drag.mode = 'pan';
      S.drag.lastX = p.x; S.drag.lastY = p.y;
      canvas.classList.add('grabbing');
    } else if (e.shiftKey || S.settings.placeMode) {
      beginPlace(p.x, p.y);            // Shift + 左键拖拽，或打开"放置模式"后左键拖拽 = 放置天体/黑洞
    } else {
      S.drag.mode = 'rotate';          // 左键拖拽 = 旋转视角
      S.drag.startX = p.x; S.drag.startY = p.y;
      S.drag.lastX = p.x; S.drag.lastY = p.y;
      S.drag.moved = 0;
      canvas.classList.add('grabbing');
    }
  }
  if (S.drag.mode) {
    try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* 个别浏览器不支持时忽略 */ }
  }
  hideTooltip();
});

canvas.addEventListener('pointermove', (e) => {
  const p = localPos(e);
  S.mouseX = p.x; S.mouseY = p.y;
  S.mouseInside = true;
  if (S.drag.mode === 'rotate') {
    const dx = p.x - S.drag.lastX, dy = p.y - S.drag.lastY;
    S.drag.moved += Math.abs(dx) + Math.abs(dy);
    camera.rotate(-dx * 0.005, dy * 0.005);
    S.drag.lastX = p.x; S.drag.lastY = p.y;
  } else if (S.drag.mode === 'pan') {
    const dx = p.x - S.drag.lastX, dy = p.y - S.drag.lastY;
    camera.pan(dx, dy);
    S.drag.lastX = p.x; S.drag.lastY = p.y;
  } else if (S.drag.mode === 'place') {
    showArrow(S.drag.startX, S.drag.startY, p.x, p.y);
  } else {
    // 没在拖拽：按住 Shift 或打开放置模式时鼠标变十字（提示可以发射天体）；标记悬停待拾取
    canvas.classList.toggle('placing', e.shiftKey || S.settings.placeMode);
    S.hoverDirty = true;
  }
});

canvas.addEventListener('pointerup', (e) => {
  const p = localPos(e);
  if (S.drag.mode === 'rotate') {
    if (S.drag.moved < 5) pickAt(p.x, p.y);   // 几乎没动 = 点击（选中 / 取消选中）
  } else if (S.drag.mode === 'place') {
    finishPlace(p.x, p.y);
  }
  if (S.drag.mode) {
    try { canvas.releasePointerCapture(e.pointerId); } catch (_) { /* 忽略 */ }
  }
  S.drag.mode = null;
  S.drag.startWorld = null;
  canvas.classList.remove('grabbing');
  canvas.classList.toggle('placing', S.settings.placeMode);
});

canvas.addEventListener('pointercancel', () => {
  S.drag.mode = null;
  S.drag.startWorld = null;
  canvas.classList.remove('grabbing');
  hideArrow();
});

canvas.addEventListener('pointerleave', () => {
  S.mouseInside = false;
  S.hoverDirty = false;
  S.hoverPick = null;
  hideTooltip();
});

canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  camera.zoom(Math.exp(e.deltaY * 0.0011));   // 指数缩放：远近手感一致
}, { passive: false });

canvas.addEventListener('dblclick', () => {
  if (S.defaultCamera) camera.setPose(S.defaultCamera);   // 双击复位视角
  S.selected = -1;
});

// ---------------- 面板 UI 绑定 ----------------
function buildPresetButtons() {
  const box = $('presets');
  PRESETS.forEach((p, i) => {
    const btn = document.createElement('button');
    btn.className = 'preset' + (i === S.presetIdx ? ' on' : '');
    const name = document.createElement('span');
    name.className = 'p-name';
    name.textContent = p.name;
    const desc = document.createElement('span');
    desc.className = 'p-desc';
    desc.textContent = p.desc;
    btn.appendChild(name);
    btn.appendChild(desc);
    btn.addEventListener('click', () => loadPreset(i));
    box.appendChild(btn);
  });
}

function updatePresetButtons() {
  document.querySelectorAll('#presets button').forEach((b, i) => {
    b.classList.toggle('on', i === S.presetIdx);
  });
}

function bindSlider(inputId, labelId, key, digits) {
  const inp = $(inputId), lab = $(labelId);
  // 初始值以 HTML 里写的 value 为准，同步进状态
  S.settings[key] = parseFloat(inp.value);
  lab.textContent = S.settings[key].toFixed(digits);
  inp.addEventListener('input', () => {
    S.settings[key] = parseFloat(inp.value);
    lab.textContent = S.settings[key].toFixed(digits);
  });
}

const btnPause = $('btn-pause');
function setPaused(paused) {
  S.settings.paused = paused;
  btnPause.classList.toggle('on', paused);
  btnPause.textContent = paused ? '继续' : '暂停';
}

function bindUI() {
  bindSlider('s-time', 'v-time', 'time', 2);
  bindSlider('s-bright', 'v-bright', 'bright', 2);
  bindSlider('s-size', 'v-size', 'size', 2);
  bindSlider('s-trail', 'v-trail', 'trail', 2);
  bindSlider('s-mass', 'v-mass', 'placeMass', 1);

  const toggles = [['t-bloom', 'bloom'], ['t-lens', 'lens'], ['t-disk', 'disk']];
  for (const [id, key] of toggles) {
    const btn = $(id);
    btn.classList.toggle('on', !!S.settings[key]);
    btn.addEventListener('click', () => {
      S.settings[key] = !S.settings[key];
      btn.classList.toggle('on', S.settings[key]);
    });
  }

  // 放置模式：打开后左键拖拽就是发射天体（与 Shift+拖拽并存，演示时不用按键盘）
  const placeBtn = $('t-place');
  function refreshPlaceBtn() {
    placeBtn.classList.toggle('on', S.settings.placeMode);
    placeBtn.textContent = S.settings.placeMode ? '放置模式：开' : '放置模式（B）';
    canvas.classList.toggle('placing', S.settings.placeMode);
  }
  function togglePlaceMode() {
    S.settings.placeMode = !S.settings.placeMode;
    refreshPlaceBtn();
  }
  placeBtn.addEventListener('click', togglePlaceMode);

  // 放置类型：天体 / 黑洞（黑洞质量固定 100，全场最多 1 个；选黑洞时自动打开放置模式，点一下画面即可放）
  $('t-star').addEventListener('click', () => {
    S.settings.placeType = 'star';
    refreshPlaceTypeUI();
  });
  $('t-bh').addEventListener('click', () => {
    if (S.bhIdx >= 0) { refreshPlaceTypeUI(); return; }   // 已有黑洞：忽略
    S.settings.placeType = 'bh';
    if (!S.settings.placeMode) {
      S.settings.placeMode = true;
      refreshPlaceBtn();
    }
    refreshPlaceTypeUI();
  });
  refreshPlaceTypeUI();

  // 积分器对比：蛙跳（能量有界）↔ 显式欧拉（能量漂移、轨道外飞）
  const integBtn = $('t-integ');
  function refreshIntegBtn() {
    const euler = S.settings.integrator === 'euler';
    integBtn.classList.toggle('on', euler);
    integBtn.textContent = euler ? '积分器：欧拉（发散）' : '积分器：蛙跳';
  }
  function toggleIntegrator() {
    S.settings.integrator = S.settings.integrator === 'euler' ? 'leapfrog' : 'euler';
    eulerAcc = 0;
    refreshIntegBtn();
  }
  integBtn.addEventListener('click', toggleIntegrator);

  btnPause.addEventListener('click', () => setPaused(!S.settings.paused));
  $('btn-reset').addEventListener('click', () => loadPreset(S.presetIdx));
  $('btn-collapse').addEventListener('click', () => {
    $('panel').classList.toggle('collapsed');
  });

  // 帮助弹窗
  const helpEl = $('help');
  $('btn-help-close').addEventListener('click', () => helpEl.classList.add('hidden'));
  helpEl.addEventListener('click', (e) => {
    if (e.target === helpEl) helpEl.classList.add('hidden');
  });

  // 键盘快捷键
  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space') {
      e.preventDefault();
      setPaused(!S.settings.paused);
    } else if (e.code === 'KeyR') {
      loadPreset(S.presetIdx);
    } else if (e.code === 'KeyB') {
      togglePlaceMode();
    } else if (e.code === 'KeyE') {
      toggleIntegrator();
    } else if (e.code === 'KeyH') {
      document.body.classList.toggle('ui-hidden');
    } else if (e.code === 'Escape') {
      S.selected = -1;
      helpEl.classList.add('hidden');
    } else if (e.key === '?' || (e.shiftKey && e.code === 'Slash')) {
      helpEl.classList.toggle('hidden');
    } else if (e.code.startsWith('Digit')) {
      const k = parseInt(e.code.slice(5), 10) - 1;
      if (k >= 0 && k < PRESETS.length) loadPreset(k);
    }
  });
}

// ---------------- HUD 与主循环 ----------------
function updateHud() {
  $('hud-n').textContent = S.n;
  const fin = Number.isFinite(S.energy);
  $('hud-e').textContent = fin ? S.energy.toFixed(3) : '—';
  // 能量偏差说明：普通场景显示相对初始能量的漂移百分比；黑洞场景标注"含黑洞吞噬"
  const de = $('hud-de');
  if (fin && S.bhIdx >= 0) {
    de.textContent = '含黑洞吞噬';
  } else if (fin && S.energyInit) {
    const pct = (S.energy - S.e0) / Math.max(Math.abs(S.e0), 1e-9) * 100;
    de.textContent = 'Δ ' + (pct >= 0 ? '+' : '') + pct.toFixed(3) + '%';
  } else {
    de.textContent = '';
  }
  $('hud-fps').textContent = Math.round(S.fps);
  // 选中标记
  const tag = $('sel-tag');
  if (S.selected >= 0) {
    tag.textContent = `已选中 #${S.selected} · Esc 取消`;
    tag.classList.remove('hidden');
  } else {
    tag.classList.add('hidden');
  }
}

let lastT = performance.now();
let uiAcc = 0;

function frame(now) {
  requestAnimationFrame(frame);
  const dtReal = Math.min(0.05, Math.max(0.001, (now - lastT) / 1000));
  lastT = now;
  S.fps += (1 / dtReal - S.fps) * 0.06;

  resize();
  const aspect = canvas.width / canvas.height;

  // 面板占画面右侧时，把场景投影中心移到未被遮挡区域的正中（面板收起/界面隐藏时平滑过渡）
  const uiHidden = document.body.classList.contains('ui-hidden');
  let panelTotal = 0;
  if (!uiHidden) panelTotal = $('panel').classList.contains('collapsed') ? 150 : 316;
  const shiftTarget = S.cssW > 0 ? -panelTotal / S.cssW : 0;
  if (!S.viewShiftInit) {
    S.viewShiftCur = shiftTarget;
    S.viewShiftInit = true;
  } else {
    S.viewShiftCur += (shiftTarget - S.viewShiftCur) * (1 - Math.exp(-dtReal * 12));
  }
  camera.viewShift = S.viewShiftCur;

  // 选中跟随：每 2 帧读回选中粒子的位置
  if (S.selected >= 0 && S.frame % 2 === 0) updateSelection();

  camera.update(dtReal, aspect);

  // 物理推进：按真实时间步进（与显示器刷新率无关），1 倍速 = 每秒 0.48 模拟单位
  // 慢动作时步长自动变小更精确，快进时自动拆成多个固定步长的子步
  if (!S.settings.paused && S.n > 0) {
    const scale = S.settings.time;
    const advance = SIM_SPEED * scale * dtReal;
    if (S.settings.integrator === 'euler') {
      // 显式欧拉：用固定粗步长（4×基础步长）推进，把误差放大到肉眼可见；总模拟时间保持一致
      eulerAcc += advance;
      while (eulerAcc >= DT_EULER) {
        stepEuler(DT_EULER);
        eulerAcc -= DT_EULER;
      }
    } else {
      const substeps = Math.max(1, Math.min(16, Math.ceil(advance / DT)));
      const dt = advance / substeps;
      for (let i = 0; i < substeps; i++) stepPhysics(dt);
    }
    // 拖尾按模拟时间等间隔采样，轨迹长度不随帧率/时间流速变化
    trailAcc += advance;
    while (trailAcc >= TRAIL_INTERVAL) {
      recordTrail();
      trailAcc -= TRAIL_INTERVAL;
    }
  }

  // 悬停拾取：鼠标动过、没在拖拽且光标在画面内时，最多每 80ms 跑一次 1×1 的 GPU 拾取（只读回 16 字节）
  if (S.hoverDirty && !S.drag.mode && S.mouseInside) {
    const nowMs = performance.now();
    if (nowMs - S.lastHoverPickAt > 80) {
      S.lastHoverPickAt = nowMs;
      S.hoverDirty = false;
      S.hoverPick = gpuPick(S.mouseX, S.mouseY);
      renderTooltip();
    }
  }

  // 周期任务：能量统计（每 20 帧，读回 1 个纹素）
  S.frame++;
  if (S.frame % 20 === 0) computeEnergy();

  render();

  // HUD 约每 0.12 秒刷新一次（不每帧改 DOM）
  uiAcc += dtReal;
  if (uiAcc > 0.12) {
    uiAcc = 0;
    updateHud();
  }
}

// ---------------- 启动 ----------------
try {
  buildPresetButtons();
  bindUI();
  resize();
  loadPreset(DEFAULT_PRESET, true);
  // 调试句柄：控制台或自动化脚本可以读状态（如 __gravity.S.energy）
  window.__gravity = {
    S, camera, loadPreset, gl, computeEnergy, placeParticle, placeBlackHole, stepPhysics, stepEuler, gpuPick,
    samplePos: (i) => { const b = new Float32Array(4); readParticleTexel(i, b); return Array.from(b); },
  };
  requestAnimationFrame((t) => {
    lastT = t;
    requestAnimationFrame(frame);
  });
} catch (e) {
  fatal(String(e.stack || e.message || e));
}
