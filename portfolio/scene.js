// © 2026 Akhil Mavallapalli. AGPL-3.0-only with attribution terms, see NOTICE.md.
import * as THREE from "three";
import { INK } from "../../js/kit/index.js";

/** Validation calibration error from the case study. Lower is better. */
const RECIPES = [
  ["BASE", 0.043, 0x9aa5b8],
  ["DECAY", 0.024, INK.mint],
  ["SMOOTH", 0.071, INK.coral],
  ["DROP", 0.026, INK.blue],
];

/** The result as a bar chart you can walk past, beside a network that is firing. */
export function build(s) {
  s.floor(22, 15, 0x8475b8, 0x7869ab, { rim: 0x55498a });
  s.box(0, 0.14, -6.9, 22, 1.2, 0.6, 0x6a5c9c);
  for (const x of [-10.7, 10.7]) s.box(x, 0.14, -3.4, 0.6, 1.2, 7.4, 0x6a5c9c);

  // bars, drawn to scale: one unit of height is 0.01 of calibration error
  RECIPES.forEach(([name, ece, color], i) => {
    const x = -8.4 + i * 3.3;
    s.box(x, 0.14, -4, 2.6, 0.5, 2.6, INK.night);
    s.box(x, 0.64, -4, 1.8, ece * 100, 1.8, color);
    s.box(x, 0.64 + ece * 100, -4, 1.9, 0.14, 1.9, color, { glow: true });
    s.sign(name, x, 0.2, -2.3, { color, cell: 0.07, frame: INK.night });
    // five seeds per recipe
    for (let k = 0; k < 5; k++) s.box(x - 0.8 + k * 0.4, 1.5, -2.35, 0.22, 0.22, 0.2, INK.gold, { glow: true, solid: false });
  });
  s.sign("CALIBRATION ERROR", -4.2, 0.14, 3.4, { color: INK.violet, cell: 0.09, frame: INK.night });

  network(s, 7, 0.4, -3.2);

  // a desk for writing the hypothesis down first
  s.table(5.2, 2.8, 3.6, 1.6);
  s.box(4.6, 1.2, 2.8, 0.9, 0.06, 1.1, INK.paper);
  s.box(5.9, 1.2, 2.6, 1.1, 0.1, 0.8, INK.steelDark);
  s.box(5.9, 1.3, 2.25, 1.1, 0.75, 0.08, INK.violet, { glow: true });
  s.person(7.8, 3.6, INK.violet, { face: -0.8 });
  for (let k = 0; k < 4; k++) s.box(9.4, 0.14 + k * 0.32, 4.8, 1.2, 0.3, 0.9, [INK.coral, INK.mint, INK.gold, INK.blue][k]);
}

function network(s, x, y, z) {
  const layers = [3, 5, 5, 2];
  const nodes = [];
  layers.forEach((n, l) => {
    for (let k = 0; k < n; k++) nodes.push({ l, p: new THREE.Vector3(s.x + x + (l - 1.5) * 1.9, y + 3.4 + (k - (n - 1) / 2) * 1.2, s.z + z + Math.sin(l * 1.4 + k) * 0.5) });
  });

  const ends = [];
  for (const a of nodes) for (const b of nodes) if (b.l === a.l + 1) ends.push(a.p, b.p);
  const wires = new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(ends),
    new THREE.LineBasicMaterial({ color: 0xe9dcff, transparent: true, opacity: 0.55 })
  );
  const cubes = new THREE.InstancedMesh(new THREE.BoxGeometry(0.6, 0.6, 0.6), new THREE.MeshBasicMaterial(), nodes.length);
  cubes.frustumCulled = false;
  s.scene.add(wires, cubes);
  s.box(x, 0.14, z, 7, 0.3, 2, INK.night);

  const o = new THREE.Object3D();
  const idle = new THREE.Color(INK.violet);
  const hot = new THREE.Color(0xfff0b0);
  const c = new THREE.Color();
  s.animate((t) => {
    nodes.forEach(({ l, p }, i) => {
      // a pulse runs forwards through the layers
      const pulse = Math.max(0, Math.sin(t * 2.4 - l * 1.1 + Math.sin(i * 7) * 0.5)) ** 4;
      o.position.copy(p);
      o.scale.setScalar(0.85 + pulse * 0.45);
      o.updateMatrix();
      cubes.setMatrixAt(i, o.matrix);
      cubes.setColorAt(i, c.copy(idle).lerp(hot, pulse));
    });
    cubes.instanceMatrix.needsUpdate = true;
    cubes.instanceColor.needsUpdate = true;
  });
}
