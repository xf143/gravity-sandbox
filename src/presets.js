// 五个预设场景：在 CPU 端生成粒子的初始状态（只生成一次，然后整块上传成 GPU 纹理）
// 纹理数据约定（每粒子 4 个 float，128×128 网格里只填前 count 个槽位）：
//   pos: x, y, z, 质量        （质量 <= 0 表示该粒子已死亡/空槽）
//   vel: vx, vy, vz, 渲染半径  （渲染半径是世界单位，点精灵大小由它换算成像素）
//   col: r, g, b, 亮度系数     （颜色本身是线性色彩，最终由 HDR + 色调映射输出）
// 物理采用自定单位制 G=1，避免天文数字带来浮点精度问题

export const TEX_W = 128;
export const TEX_H = 128;
export const MAXN = TEX_W * TEX_H;   // 粒子槽位上限 = 16384
export const BH_MASS = 80;           // 质量超过此值视为黑洞（不画成粒子，走后处理透镜/吸积盘）
export const BH_RADIUS = 0.42;       // 黑洞阴影的世界半径（换算屏幕像素用）

const G = 1.0;

// 确定性伪随机数生成器（同一种子每次生成同一个场景，方便复现与截图）
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// 标准正态随机数（Box-Muller 变换）
function gauss(rnd) {
  let u = 0;
  while (u === 0) u = rnd();
  const v = rnd();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function makeBuffers() {
  return {
    pos: new Float32Array(MAXN * 4),
    vel: new Float32Array(MAXN * 4),
    col: new Float32Array(MAXN * 4),
  };
}

// 把第 i 个粒子的全部属性写进三张缓冲
function put(b, i, px, py, pz, m, vx, vy, vz, r, cr, cg, cb, a) {
  const j = i * 4;
  b.pos[j] = px; b.pos[j + 1] = py; b.pos[j + 2] = pz; b.pos[j + 3] = m;
  b.vel[j] = vx; b.vel[j + 1] = vy; b.vel[j + 2] = vz; b.vel[j + 3] = r;
  b.col[j] = cr; b.col[j + 1] = cg; b.col[j + 2] = cb; b.col[j + 3] = a;
}

// ---- 预设 1：双星互绕 ----
// 两个等质量天体在圆轨道上互绕：v = sqrt(G·m / (4a))（a 是到质心的距离）
function buildBinary() {
  const b = makeBuffers();
  const a = 3.0, m = 1.0;
  const v = Math.sqrt(G * m / (4 * a));
  put(b, 0,  a, 0, 0, m,  0,  v, 0, 0.14, 1.00, 0.78, 0.45, 1.7);   // 暖金色
  put(b, 1, -a, 0, 0, m,  0, -v, 0, 0.14, 0.55, 0.78, 1.00, 1.7);   // 冷蓝色
  return { ...b, count: 2, camera: { yaw: 0.45, pitch: 0.35, distance: 6.5 }, bhIndex: -1, time: 1.0 };
}

// ---- 预设 2：三体 8 字轨道 ----
// Chenciner–Montgomery（2000）周期解：三个等质量天体沿同一条 8 字互相追逐
// 初值是数学上精确的周期解，所以长时间积分也不会散
function buildFigure8() {
  const b = makeBuffers();
  const x = 0.97000436, y = -0.24308753;
  const vx = 0.466203685, vy = 0.43236573;
  put(b, 0,   x,  y, 0, 1, vx, vy, 0, 0.04, 1.00, 0.55, 0.30, 1.7);   // 橙
  put(b, 1,  -x, -y, 0, 1, vx, vy, 0, 0.04, 0.45, 0.92, 0.72, 1.7);   // 青
  put(b, 2, 0.0, 0.0, 0, 1, -2 * vx, -2 * vy, 0, 0.04, 0.55, 0.62, 1.00, 1.7); // 蓝紫
  return { ...b, count: 3, camera: { yaw: 0.0, pitch: 0.12, distance: 2.6 }, bhIndex: -1, time: 1.0 };
}

// ---- 预设 3：随机星团 ----
// 球内均匀分布 + 维里平衡的速度弥散（σ = sqrt(G·M / (5R))），会先坍缩再反弹
function buildCluster() {
  const b = makeBuffers();
  const rnd = mulberry32(20261);
  const n = 1800, R = 6.0, m = 0.02;
  const M = n * m;
  const sigma = Math.sqrt(G * M / (5 * R));

  const palette = [
    [0.72, 0.82, 1.00], [0.72, 0.82, 1.00], [0.82, 0.88, 1.00],
    [0.95, 0.95, 1.00], [1.00, 0.92, 0.78], [1.00, 0.78, 0.55],
    [0.85, 0.72, 1.00],
  ];

  const vels = [];
  let mvx = 0, mvy = 0, mvz = 0;
  for (let i = 0; i < n; i++) {
    // 球内均匀分布：方向取各向同性高斯再归一化，半径按 u^(1/3) 分布
    let dx = gauss(rnd), dy = gauss(rnd), dz = gauss(rnd);
    const dl = Math.hypot(dx, dy, dz) || 1;
    dx /= dl; dy /= dl; dz /= dl;
    const rr = R * Math.cbrt(rnd());
    // 速度弥散：速度减去整体平均值，保证总动量为零（星团质心不动）
    const vx = gauss(rnd) * sigma, vy = gauss(rnd) * sigma, vz = gauss(rnd) * sigma;
    vels.push([vx, vy, vz]);
    mvx += vx; mvy += vy; mvz += vz;
  }
  mvx /= n; mvy /= n; mvz /= n;

  for (let i = 0; i < n; i++) {
    let dx = gauss(rnd), dy = gauss(rnd), dz = gauss(rnd);
    const dl = Math.hypot(dx, dy, dz) || 1;
    dx /= dl; dy /= dl; dz /= dl;
    const rr = R * Math.cbrt(rnd());
    // 亮度分三档：少量亮星（暖白、点大）+ 中等 + 大量暗星（偏蓝、点小），避免满屏一样亮显得乱
    const tier = rnd();
    let alpha, rad, c;
    if (tier < 0.12) {
      alpha = 0.95; rad = 0.046;
      c = [1.00, 0.90, 0.78];
    } else if (tier < 0.45) {
      alpha = 0.55; rad = 0.032;
      c = palette[Math.floor(rnd() * palette.length)];
    } else {
      alpha = 0.30; rad = 0.026;
      c = [0.62, 0.74, 1.00];
    }
    const v = vels[i];
    put(b, i, dx * rr, dy * rr, dz * rr, m,
      v[0] - mvx, v[1] - mvy, v[2] - mvz, rad,
      c[0], c[1], c[2], alpha);
  }
  return { ...b, count: n, camera: { yaw: 0.6, pitch: 0.30, distance: 18.0 }, bhIndex: -1, time: 1.0 };
}

// 带软化的圆轨道速度：v_c = sqrt(G·M·r² / (r² + ε²)^(3/2))
// 和力着色器里的软化势一致（软化把中心天体抹平成有限大小的"软核"，内圈粒子按这个公式才是真正的圆轨道）
function vCircSoft(M, r, eps) {
  return Math.sqrt(G * M * r * r / Math.pow(r * r + eps * eps, 1.5));
}

// ---- 预设 4：双星系碰撞 ----
// 两个旋涡星系盘各带一个中心核，相向而行（画面担当）
// 盘内粒子绕中心质量做圆轨道运动：v_c = sqrt(G·Mc / r)，颜色按半径从内圈暖色过渡到外圈冷色
function buildGalaxy() {
  const b = makeBuffers();
  const rnd = mulberry32(7777);
  const per = 2400, bulge = 180, Rd = 4.2, Mc = 60.0, mp = 0.004;
  const E_CORE = 0.18;   // 核-盘粒子对的软化长度（ε + 0.3·(0.36 + 0.05) ≈ 0.18），算圆轨道速度用
  let idx = 0;

  function addDisk(cx, cy, vx0, vy0, warm, cool, coreCol, bulgeCol) {
    // 中心核：质量大、半径大，渲染成亮核（偏橙红）
    put(b, idx++, cx, cy, 0, Mc, vx0, vy0, 0, 0.36, coreCol[0], coreCol[1], coreCol[2], 1.35);
    // 核球：中心一小团暖色粒子，让核心看起来是发光的云团而不是一个点
    for (let i = 0; i < bulge; i++) {
      const rr = 0.12 + 0.83 * Math.sqrt(rnd());    // 从 0.12 起，不扎进软化核最中心
      const ang = rnd() * Math.PI * 2;
      const px = cx + rr * Math.cos(ang);
      const py = cy + rr * Math.sin(ang);
      const pz = gauss(rnd) * 0.08;
      const vc = vCircSoft(Mc, rr, E_CORE);
      const vx = -vc * Math.sin(ang) + vx0;
      const vy = vc * Math.cos(ang) + vy0;
      const j = (rnd() - 0.5) * 0.12;
      put(b, idx++, px, py, pz, mp, vx, vy, 0, 0.07 + 0.03 * rnd(),
        Math.max(0, bulgeCol[0] + j), Math.max(0, bulgeCol[1] + j), Math.max(0, bulgeCol[2] + j),
        0.7 + 0.3 * rnd());
    }
    for (let i = 0; i < per; i++) {
      const rr = 0.18 + (Rd - 0.18) * Math.pow(rnd(), 0.82);     // 半径分布：中心稍密、外缘拉长（内缘留 0.18）
      let ang;
      if (rnd() < 0.72) {
        // 两条对数螺旋臂：角度随 ln(r) 线性增长 + 随机抖动（沿臂撒粒子）
        const arm = rnd() < 0.5 ? 0 : Math.PI;
        ang = arm + 1.6 * Math.log(Math.max(rr, 0.3) / 0.6) + gauss(rnd) * 0.34;
      } else {
        ang = rnd() * Math.PI * 2;               // 其余粒子均匀铺底
      }
      const px = cx + rr * Math.cos(ang);
      const py = cy + rr * Math.sin(ang);
      const pz = gauss(rnd) * 0.10;              // 盘有很薄的厚度，不再是一张纸
      const vc = vCircSoft(Mc, rr, E_CORE);      // 绕中心质量的圆轨道速度（含软化修正）
      const vx = -vc * Math.sin(ang) + vx0;
      const vy = vc * Math.cos(ang) + vy0;
      const vz = gauss(rnd) * 0.05;
      // 颜色按半径 t 从内圈暖色插值到外圈冷色（smoothstep 过渡）+ 轻微随机颗粒
      const t = rr / Rd;
      const k = t * t * (3 - 2 * t);
      const cr2 = Math.max(0, warm[0] * (1 - k) + cool[0] * k + (rnd() - 0.5) * 0.10);
      const cg2 = Math.max(0, warm[1] * (1 - k) + cool[1] * k + (rnd() - 0.5) * 0.10);
      const cb2 = Math.max(0, warm[2] * (1 - k) + cool[2] * k + (rnd() - 0.5) * 0.10);
      const a = 0.36 + 0.28 * (1 - t) + 0.20 * rnd();       // 内圈更亮
      const rad = 0.048 + 0.024 * rnd();                    // 粒子大小略有差异
      put(b, idx++, px, py, pz, mp, vx, vy, vz, rad, cr2, cg2, cb2, a);
    }
  }

  // 左盘：暖橙 → 蓝（核偏橙红）；右盘：蓝白 → 紫；两盘沿 x 轴相向而行
  // 初始间距 ±8：两个大核互相吸引会越掉越快，约 5 个模拟时间单位相撞（1.2× 流速下约 9 秒）
  addDisk(-8.0, 0,  0.6,  0.10, [1.00, 0.56, 0.22], [0.30, 0.46, 1.00],
          [1.00, 0.52, 0.22], [1.00, 0.62, 0.30]);
  addDisk( 8.0, 0, -0.6, -0.10, [0.88, 0.80, 1.00], [0.48, 0.40, 1.00],
          [0.86, 0.78, 1.00], [0.82, 0.84, 1.00]);

  return { ...b, count: idx, camera: { yaw: 0.35, pitch: 0.35, distance: 26.0 }, bhIndex: -1, time: 1.2 };
}

// ---- 预设 5：潮汐撕裂 ----
// 一个维里平衡的星团掠过黑洞：近端受力大于远端被拉成星流（面条化）
// 黑洞质量 100（超过 BH_MASS，渲染时不画成点，由后处理画透镜与吸积盘）
function buildTidal() {
  const b = makeBuffers();
  const rnd = mulberry32(9001);
  const n = 2200, R = 2.2, mp = 0.002;
  const Mbh = 100.0;
  const M = n * mp;
  const sigma = Math.sqrt(G * M / (5 * R));
  const cx = -7.5, cy = 3.0;         // 星团从黑洞左侧掠过（右侧是控制面板，放左边不挡）

  for (let i = 0; i < n; i++) {
    const ang = rnd() * Math.PI * 2;
    const rr = R * Math.sqrt(rnd());
    const px = cx + rr * Math.cos(ang);
    const py = cy + rr * Math.sin(ang);
    const pz = (rnd() - 0.5) * 0.3;             // 加一点点厚度，避免完全共面
    // 整体朝黑洞方向运动 + 维里弥散支撑星团（不冷坍缩）
    const vx =  2.0 + gauss(rnd) * sigma;
    const vy =  0.6 + gauss(rnd) * sigma;
    const vz = gauss(rnd) * sigma * 0.6;
    const warm = rnd();
    // 大部分偏冷白蓝，少量暖色点缀
    const cr = 0.72 + 0.22 * warm;
    const cg = 0.80 + 0.12 * warm;
    const cb = 1.00 - 0.15 * warm;
    put(b, i, px, py, pz, mp, vx, vy, vz, 0.035, cr, cg, cb, 0.55);
  }
  // 最后一个槽位放黑洞本体（速度为零，静止在原点附近）
  put(b, n, 0, 0, 0, Mbh, 0, 0, 0, BH_RADIUS, 0, 0, 0, 0);

  return {
    ...b,
    count: n + 1,
    camera: { yaw: 0.45, pitch: 0.30, distance: 14.0 },
    bhIndex: n,          // 黑洞放在第 n 个槽位（星团占 0..n-1）
    time: 1.2,
  };
}

// 面板里显示的顺序与默认选中的场景（3 = 双星系碰撞）
export const PRESETS = [
  { name: '双星互绕', desc: '等质量圆轨道，能量守恒最干净的演示', build: buildBinary },
  { name: '三体 8 字轨道', desc: 'Chenciner–Montgomery 周期解，三天体沿同一 8 字追逐', build: buildFigure8 },
  { name: '随机星团', desc: '维里平衡球状星团，坍缩后再反弹', build: buildCluster },
  { name: '双星系碰撞', desc: '一橙一蓝两个旋涡星系相向而行', build: buildGalaxy },
  { name: '潮汐撕裂', desc: '星团掠过黑洞被拉成星流，黑洞带透镜与吸积盘', build: buildTidal },
];
export const DEFAULT_PRESET = 3;
