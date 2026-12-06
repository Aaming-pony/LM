import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

import { applyOpeningPose } from './opening-motion.js';

const play = document.querySelector('#play');
const canvas = document.querySelector('#stage');
const status = document.querySelector('#status');
const picker = document.querySelector('#model');
const time = document.querySelector('#time');
const cue = document.querySelector('#cue');

try {
  const response = await fetch('./assets/storyboard/dance-timeline.json');
  if (!response.ok) throw new Error('无法读取分镜时间轴。');
  const timeline = await response.json();
  startPreview(timeline);
} catch (error) {
  status.textContent = error.message;
  picker.disabled = true;
}

function startPreview(timeline) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setSize(timeline.output.width, timeline.output.height, false);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x252838);
  const camera = new THREE.PerspectiveCamera(32, timeline.output.width / timeline.output.height, 0.01, 100);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x48435a, 2));
  const key = new THREE.DirectionalLight(0xffffff, 2);
  key.position.set(3, 5, 4);
  scene.add(key, new THREE.GridHelper(10, 20, 0x737591, 0x43465a));
  const cast = new THREE.Group();
  scene.add(cast);
  const loader = new GLTFLoader();
  let loadedModel;
  let openingCharacter;
  let animationFrame;

  function draw() {
    const seconds = Number(time.value);
    const segment = timeline.segments.find(({ end }) => seconds < end) ?? timeline.segments.at(-1);
    if (openingCharacter) applyOpeningPose(openingCharacter.joints, seconds);
    cue.textContent = `${seconds.toFixed(2)} 秒 · ${segment.action}`;
    renderer.render(scene, camera);
  }

  camera.position.set(0, 1.2, 5);
  camera.lookAt(0, 0.85, 0);
  time.max = timeline.output.durationSeconds;
  time.disabled = false;
  time.addEventListener('input', () => {
    cancelAnimationFrame(animationFrame);
    draw();
  });
  play.addEventListener('click', () => {
    cancelAnimationFrame(animationFrame);
    const started = performance.now();
    function tick(now) {
      const seconds = Math.min(2, (now - started) / 1000);
      time.value = seconds;
      draw();
      if (seconds < 2) animationFrame = requestAnimationFrame(tick);
    }
    animationFrame = requestAnimationFrame(tick);
  });
  import('./local-assets/character.js').then(({ createLocalCharacter }) => {
    if (loadedModel) return;
    openingCharacter = createLocalCharacter();
    loadedModel = openingCharacter.root;
    cast.add(loadedModel);
    play.disabled = false;
    status.textContent = '本地角色原型 · 已编排 0–2 秒';
    draw();
  }).catch(() => {
    if (!loadedModel) status.textContent = '请选择带骨骼的 GLB。';
  });
  draw();

  picker.addEventListener('change', async () => {
    const file = picker.files[0];
    if (!file) return;
    picker.disabled = true;
    status.textContent = '正在读取模型…';
    const url = URL.createObjectURL(file);
    try {
      const { scene: candidate } = await loader.loadAsync(url);
      const bounds = new THREE.Box3().setFromObject(candidate);
      const size = bounds.getSize(new THREE.Vector3());
      if (!(size.y > 0) || !Number.isFinite(size.y)) throw new Error('模型没有可预览的有效高度。');
      const center = bounds.getCenter(new THREE.Vector3());
      candidate.position.sub(new THREE.Vector3(center.x, bounds.min.y, center.z));
      const next = new THREE.Group();
      next.add(candidate);
      next.scale.setScalar(1.7 / size.y);
      let bones = 0;
      candidate.traverse(node => { if (node.isBone) bones += 1; });
      cancelAnimationFrame(animationFrame);
      openingCharacter = undefined;
      play.disabled = true;
      if (loadedModel) cast.remove(loadedModel);
      cast.add(next);
      loadedModel = next;
      const halfFov = THREE.MathUtils.degToRad(camera.fov / 2);
      const halfWidth = size.x * next.scale.x / 2;
      const depth = size.z * next.scale.z / 2;
      const distance = 1.15 * Math.max(0.85, halfWidth / camera.aspect) / Math.tan(halfFov) + depth;
      camera.position.set(0, 0.85, distance);
      camera.lookAt(0, 0.85, 0);
      status.textContent = `${file.name} · ${bones} 根骨骼 · 当前为静态模型预览`;
      draw();
    } catch (error) {
      status.textContent = `无法预览 ${file.name}：${error.message}`;
    } finally {
      URL.revokeObjectURL(url);
      picker.disabled = false;
      picker.value = '';
    }
  });
}
