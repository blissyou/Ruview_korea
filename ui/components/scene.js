// Three.js 씬(Scene) 설정 - WiFi DensePose 3D 시각화
// 카메라, 조명, 렌더러, OrbitControls를 관리합니다.

export class Scene {
  constructor(container) {
    this.container = typeof container === 'string'
      ? document.getElementById(container)
      : container;

    if (!this.container) {
      throw new Error('씬 컨테이너 요소를 찾을 수 없습니다.');
    }

    this.scene = null;
    this.camera = null;
    this.renderer = null;
    this.controls = null;
    this.clock = null;
    this.animationId = null;
    this.updateCallbacks = [];
    this.isRunning = false;

    this._init();
  }

  _init() {
    const width = this.container.clientWidth || 960;
    const height = this.container.clientHeight || 640;

    // 씬 생성
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0a0a1a); // 어두운 배경
    this.scene.fog = new THREE.FogExp2(0x0a0a1a, 0.008); // 원경 안개 효과

    // 카메라 - 방을 3/4 각도에서 볼 수 있도록 위치 설정
    this.camera = new THREE.PerspectiveCamera(55, width / height, 0.1, 500);
    this.camera.position.set(8, 7, 10);
    this.camera.lookAt(0, 1.5, 0);

    // 렌더러
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance'
    });
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true; // 그림자 활성화
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.container.appendChild(this.renderer.domElement);

    // OrbitControls (마우스 조작)
    this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true; // 부드러운 회전 효과
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 3;
    this.controls.maxDistance = 30;
    this.controls.maxPolarAngle = Math.PI * 0.85; // 바닥 아래로 카메라가 내려가지 않도록 제한
    this.controls.target.set(0, 1.2, 0);
    this.controls.update();

    // 조명 설정
    this._setupLights();

    // 애니메이션 델타 계산을 위한 클럭
    this.clock = new THREE.Clock();

    // 리사이즈 처리
    this._resizeObserver = new ResizeObserver(() => this._onResize());
    this._resizeObserver.observe(this.container);
    window.addEventListener('resize', () => this._onResize());
  }

  _setupLights() {
    // 주변광(Ambient Light) - 기술적인 느낌을 위해 미세한 파란색 가미
    const ambient = new THREE.AmbientLight(0x223355, 0.4);
    this.scene.add(ambient);

    // 반구광(Hemisphere Light) - 하늘/지면 그라데이션 조명
    const hemi = new THREE.HemisphereLight(0x4488cc, 0x112233, 0.5);
    hemi.position.set(0, 20, 0);
    this.scene.add(hemi);

    // 주 조명(Key Light) - 상단 오른쪽에서 비치는 따뜻한 직사광선
    const keyLight = new THREE.DirectionalLight(0xffeedd, 0.8);
    keyLight.position.set(5, 10, 5);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.width = 1024;
    keyLight.shadow.mapSize.height = 1024;
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 30;
    keyLight.shadow.camera.left = -10;
    keyLight.shadow.camera.right = 10;
    keyLight.shadow.camera.top = 10;
    keyLight.shadow.camera.bottom = -10;
    this.scene.add(keyLight);

    // 보조 조명(Fill Light) - 왼쪽에서 비치는 차가운 조명
    const fillLight = new THREE.DirectionalLight(0x88aaff, 0.3);
    fillLight.position.set(-5, 6, -3);
    this.scene.add(fillLight);

    // 인체 하단에서 비치는 부드러운 상향 조명
    const uplight = new THREE.PointLight(0x0066ff, 0.4, 8);
    uplight.position.set(0, 0.1, 0);
    this.scene.add(uplight);
  }

  // 매 프레임마다 실행될 업데이트 콜백 등록 (deltaTime, elapsedTime 전달)
  onUpdate(callback) {
    this.updateCallbacks.push(callback);
    return () => {
      const idx = this.updateCallbacks.indexOf(callback);
      if (idx !== -1) this.updateCallbacks.splice(idx, 1);
    };
  }

  // 렌더링 루프 시작
  start() {
    if (this.isRunning) return;
    this.isRunning = true;
    this.clock.start();
    this._animate();
  }

  // 렌더링 루프 중단
  stop() {
    this.isRunning = false;
    if (this.animationId !== null) {
      cancelAnimationFrame(this.animationId);
      this.animationId = null;
    }
  }

  _animate() {
    if (!this.isRunning) return;
    this.animationId = requestAnimationFrame(() => this._animate());

    const delta = this.clock.getDelta();
    const elapsed = this.clock.getElapsedTime();

    // 등록된 업데이트 콜백 실행
    for (const cb of this.updateCallbacks) {
      cb(delta, elapsed);
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  _onResize() {
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    if (width === 0 || height === 0) return;

    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  // 씬에 객체 추가
  add(object) {
    this.scene.add(object);
  }

  // 씬에서 객체 제거
  remove(object) {
    this.scene.remove(object);
  }

  // 외부 접근을 위한 Three.js 씬, 카메라, 렌더러 반환
  getScene() { return this.scene; }
  getCamera() { return this.camera; }
  getRenderer() { return this.renderer; }

  // 카메라 위치를 기본값으로 재설정
  resetCamera() {
    this.camera.position.set(8, 7, 10);
    this.controls.target.set(0, 1.2, 0);
    this.controls.update();
  }

  dispose() {
    this.stop();
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
    }
    window.removeEventListener('resize', this._onResize);
    this.controls.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode) {
      this.renderer.domElement.parentNode.removeChild(this.renderer.domElement);
    }
    this.updateCallbacks = [];
  }
}
