// 3D 인체 모델 - WiFi DensePose 시각화
// DensePose의 24개 신체 부위를 단순한 기하 구조를 사용하여 3D 위치로 매핑합니다.

export class BodyModel {
  // DensePose 신체 부위 ID (1-24)
  static PARTS = {
    TORSO_BACK: 1,
    TORSO_FRONT: 2,
    RIGHT_HAND: 3,
    LEFT_HAND: 4,
    LEFT_FOOT: 5,
    RIGHT_FOOT: 6,
    RIGHT_UPPER_LEG_BACK: 7,
    LEFT_UPPER_LEG_BACK: 8,
    RIGHT_UPPER_LEG_FRONT: 9,
    LEFT_UPPER_LEG_FRONT: 10,
    RIGHT_LOWER_LEG_BACK: 11,
    LEFT_LOWER_LEG_BACK: 12,
    RIGHT_LOWER_LEG_FRONT: 13,
    LEFT_LOWER_LEG_FRONT: 14,
    LEFT_UPPER_ARM_FRONT: 15,
    RIGHT_UPPER_ARM_FRONT: 16,
    LEFT_UPPER_ARM_BACK: 17,
    RIGHT_UPPER_ARM_BACK: 18,
    LEFT_LOWER_ARM_FRONT: 19,
    RIGHT_LOWER_ARM_FRONT: 20,
    LEFT_LOWER_ARM_BACK: 21,
    RIGHT_LOWER_ARM_BACK: 22,
    HEAD_RIGHT: 23,
    HEAD_LEFT: 24
  };

  // 뼈대를 그리기 위한 스켈레톤 연결 쌍
  static BONE_CONNECTIONS = [
    // 척추 (Spine)
    ['pelvis', 'spine'],
    ['spine', 'chest'],
    ['chest', 'neck'],
    ['neck', 'head'],
    // 왼팔
    ['chest', 'left_shoulder'],
    ['left_shoulder', 'left_elbow'],
    ['left_elbow', 'left_wrist'],
    // 오른팔
    ['chest', 'right_shoulder'],
    ['right_shoulder', 'right_elbow'],
    ['right_elbow', 'right_wrist'],
    // 왼다리
    ['pelvis', 'left_hip'],
    ['left_hip', 'left_knee'],
    ['left_knee', 'left_ankle'],
    // 오른다리
    ['pelvis', 'right_hip'],
    ['right_hip', 'right_knee'],
    ['right_knee', 'right_ankle']
  ];

  constructor() {
    this.group = new THREE.Group();
    this.group.name = 'body-model';

    // 업데이트를 위한 신체 부위 메시 참조 저장
    this.joints = {};
    this.limbs = {};
    this.bones = [];
    this.partMeshes = {};

    // 현재 포즈 상태
    this.confidence = 0;
    this.isVisible = false;
    this.targetPositions = {};
    this.currentPositions = {};

    // 재질 (Materials)
    this._materials = this._createMaterials();

    // 신체 구축
    this._buildBody();

    // 초기 상태는 숨김
    this.group.visible = false;
  }

  _createMaterials() {
    // 신뢰도 기반 색상: 차가운 파랑(낮음) -> 따뜻한 오렌지(높음)
    const jointMat = new THREE.MeshPhongMaterial({
      color: 0x00aaff,
      emissive: 0x003366,
      emissiveIntensity: 0.3,
      shininess: 60,
      transparent: true,
      opacity: 0.9
    });

    const limbMat = new THREE.MeshPhongMaterial({
      color: 0x0088dd,
      emissive: 0x002244,
      emissiveIntensity: 0.2,
      shininess: 40,
      transparent: true,
      opacity: 0.85
    });

    const headMat = new THREE.MeshPhongMaterial({
      color: 0x00ccff,
      emissive: 0x004466,
      emissiveIntensity: 0.4,
      shininess: 80,
      transparent: true,
      opacity: 0.9
    });

    const boneMat = new THREE.LineBasicMaterial({
      color: 0x00ffcc,
      transparent: true,
      opacity: 0.6,
      linewidth: 2
    });

    return { joint: jointMat, limb: limbMat, head: headMat, bone: boneMat };
  }

  _buildBody() {
    // 기본 T-포즈 관절 위치 (Y-up 좌표계)
    // 단위는 미터, 대략적인 인체 비율 (키 1.75m 기준)
    const defaultJoints = {
      head:            { x: 0, y: 1.70, z: 0 },
      neck:            { x: 0, y: 1.55, z: 0 },
      chest:           { x: 0, y: 1.35, z: 0 },
      spine:           { x: 0, y: 1.10, z: 0 },
      pelvis:          { x: 0, y: 0.90, z: 0 },
      left_shoulder:   { x: -0.22, y: 1.48, z: 0 },
      right_shoulder:  { x:  0.22, y: 1.48, z: 0 },
      left_elbow:      { x: -0.45, y: 1.20, z: 0 },
      right_elbow:     { x:  0.45, y: 1.20, z: 0 },
      left_wrist:      { x: -0.55, y: 0.95, z: 0 },
      right_wrist:     { x:  0.55, y: 0.95, z: 0 },
      left_hip:        { x: -0.12, y: 0.88, z: 0 },
      right_hip:       { x:  0.12, y: 0.88, z: 0 },
      left_knee:       { x: -0.13, y: 0.50, z: 0 },
      right_knee:      { x:  0.13, y: 0.50, z: 0 },
      left_ankle:      { x: -0.13, y: 0.08, z: 0 },
      right_ankle:     { x:  0.13, y: 0.08, z: 0 }
    };

    // 관절 구체(sphere) 생성
    const jointGeom = new THREE.SphereGeometry(0.035, 12, 12);
    const headGeom = new THREE.SphereGeometry(0.10, 16, 16);

    for (const [name, pos] of Object.entries(defaultJoints)) {
      const geom = name === 'head' ? headGeom : jointGeom;
      const mat = name === 'head' ? this._materials.head.clone() : this._materials.joint.clone();
      const mesh = new THREE.Mesh(geom, mat);
      mesh.position.set(pos.x, pos.y, pos.z);
      mesh.castShadow = true;
      mesh.name = `joint-${name}`;
      this.group.add(mesh);
      this.joints[name] = mesh;
      this.currentPositions[name] = { ...pos };
      this.targetPositions[name] = { ...pos };
    }

    // 관절을 연결하는 사지 실린더(cylinder) 생성
    const limbDefs = [
      { name: 'torso_upper', from: 'chest', to: 'neck', radius: 0.06 },
      { name: 'torso_lower', from: 'spine', to: 'chest', radius: 0.07 },
      { name: 'hip_section', from: 'pelvis', to: 'spine', radius: 0.065 },
      { name: 'left_upper_arm', from: 'left_shoulder', to: 'left_elbow', radius: 0.03 },
      { name: 'right_upper_arm', from: 'right_shoulder', to: 'right_elbow', radius: 0.03 },
      { name: 'left_forearm', from: 'left_elbow', to: 'left_wrist', radius: 0.025 },
      { name: 'right_forearm', from: 'right_elbow', to: 'right_wrist', radius: 0.025 },
      { name: 'left_thigh', from: 'left_hip', to: 'left_knee', radius: 0.04 },
      { name: 'right_thigh', from: 'right_hip', to: 'right_knee', radius: 0.04 },
      { name: 'left_shin', from: 'left_knee', to: 'left_ankle', radius: 0.03 },
      { name: 'right_shin', from: 'right_knee', to: 'right_ankle', radius: 0.03 },
      { name: 'left_clavicle', from: 'chest', to: 'left_shoulder', radius: 0.025 },
      { name: 'right_clavicle', from: 'chest', to: 'right_shoulder', radius: 0.025 },
      { name: 'left_pelvis', from: 'pelvis', to: 'left_hip', radius: 0.03 },
      { name: 'right_pelvis', from: 'pelvis', to: 'right_hip', radius: 0.03 },
      { name: 'neck_head', from: 'neck', to: 'head', radius: 0.025 }
    ];

    for (const def of limbDefs) {
      const limb = this._createLimb(def.from, def.to, def.radius);
      limb.name = `limb-${def.name}`;
      this.group.add(limb);
      this.limbs[def.name] = { mesh: limb, from: def.from, to: def.to, radius: def.radius };
    }

    // 스켈레톤 뼈대 선(line) 생성
    this._createBoneLines();

    // DensePose 부위 활성화를 위한 신체 부위 글로우(glow) 메시 생성
    this._createPartGlows();
  }

  _createLimb(fromName, toName, radius) {
    const from = this.currentPositions[fromName];
    const to = this.currentPositions[toName];
    const dir = new THREE.Vector3(to.x - from.x, to.y - from.y, to.z - from.z);
    const length = dir.length();

    const geom = new THREE.CylinderGeometry(radius, radius, length, 8, 1);
    const mat = this._materials.limb.clone();
    const mesh = new THREE.Mesh(geom, mat);
    mesh.castShadow = true;

    this._positionLimb(mesh, from, to, length);
    return mesh;
  }

  _positionLimb(mesh, from, to, length) {
    const mid = {
      x: (from.x + to.x) / 2,
      y: (from.y + to.y) / 2,
      z: (from.z + to.z) / 2
    };
    mesh.position.set(mid.x, mid.y, mid.z);

    const dir = new THREE.Vector3(to.x - from.x, to.y - from.y, to.z - from.z).normalize();
    const up = new THREE.Vector3(0, 1, 0);

    if (Math.abs(dir.dot(up)) < 0.999) {
      const quat = new THREE.Quaternion();
      quat.setFromUnitVectors(up, dir);
      mesh.quaternion.copy(quat);
    }

    // 실린더 길이 업데이트
    mesh.scale.y = length / mesh.geometry.parameters.height;
  }

  _createBoneLines() {
    const boneGeom = new THREE.BufferGeometry();
    // 매 프레임마다 위치를 업데이트함
    const positions = new Float32Array(BodyModel.BONE_CONNECTIONS.length * 6);
    boneGeom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const boneLine = new THREE.LineSegments(boneGeom, this._materials.bone);
    boneLine.name = 'skeleton-bones';
    this.group.add(boneLine);
    this._boneLine = boneLine;
  }

  _createPartGlows() {
    // 각 DensePose 신체 영역에 대해 미세한 글로우 표시기 생성
    // 감지 중인 부위에 따라 불이 들어옴
    const partRegions = {
      torso: { pos: [0, 1.2, 0], scale: [0.2, 0.3, 0.1], parts: [1, 2] },
      left_upper_arm: { pos: [-0.35, 1.35, 0], scale: [0.06, 0.15, 0.06], parts: [15, 17] },
      right_upper_arm: { pos: [0.35, 1.35, 0], scale: [0.06, 0.15, 0.06], parts: [16, 18] },
      left_lower_arm: { pos: [-0.50, 1.08, 0], scale: [0.05, 0.13, 0.05], parts: [19, 21] },
      right_lower_arm: { pos: [0.50, 1.08, 0], scale: [0.05, 0.13, 0.05], parts: [20, 22] },
      left_hand: { pos: [-0.55, 0.95, 0], scale: [0.04, 0.04, 0.03], parts: [4] },
      right_hand: { pos: [0.55, 0.95, 0], scale: [0.04, 0.04, 0.03], parts: [3] },
      left_upper_leg: { pos: [-0.13, 0.70, 0], scale: [0.07, 0.18, 0.07], parts: [8, 10] },
      right_upper_leg: { pos: [0.13, 0.70, 0], scale: [0.07, 0.18, 0.07], parts: [7, 9] },
      left_lower_leg: { pos: [-0.13, 0.30, 0], scale: [0.05, 0.18, 0.05], parts: [12, 14] },
      right_lower_leg: { pos: [0.13, 0.30, 0], scale: [0.05, 0.18, 0.05], parts: [11, 13] },
      left_foot: { pos: [-0.13, 0.05, 0.03], scale: [0.04, 0.03, 0.06], parts: [5] },
      right_foot: { pos: [0.13, 0.05, 0.03], scale: [0.04, 0.03, 0.06], parts: [6] },
      head: { pos: [0, 1.72, 0], scale: [0.09, 0.10, 0.09], parts: [23, 24] }
    };

    const glowGeom = new THREE.SphereGeometry(1, 8, 8);

    for (const [name, region] of Object.entries(partRegions)) {
      const mat = new THREE.MeshBasicMaterial({
        color: 0x00ffcc,
        transparent: true,
        opacity: 0,
        depthWrite: false
      });
      const mesh = new THREE.Mesh(glowGeom, mat);
      mesh.position.set(...region.pos);
      mesh.scale.set(...region.scale);
      mesh.name = `part-glow-${name}`;
      this.group.add(mesh);
      for (const partId of region.parts) {
        this.partMeshes[partId] = mesh;
      }
    }
  }

  // 키포인트 배열로부터 포즈 업데이트
  // keypoints: 정규화된 [0,1] 좌표를 가진 {x, y, confidence} 배열
  // 매핑은 COCO 17개 키포인트 형식을 따름:
  // 0:코, 1:왼눈, 2:오른눈, 3:왼귀, 4:오른귀,
  // 5:왼쪽어깨, 6:오른쪽어깨, 7:왼쪽팔꿈치, 8:오른쪽팔꿈치,
  // 9:왼쪽손목, 10:오른쪽손목, 11:왼쪽엉덩이, 12:오른쪽엉덩이,
  // 13:왼쪽무릎, 14:오른쪽무릎, 15:왼쪽발목, 16:오른쪽발목
  updateFromKeypoints(keypoints, personConfidence) {
    if (!keypoints || keypoints.length < 17) return;

    this.confidence = personConfidence || 0;
    this.isVisible = this.confidence > 0.15;
    this.group.visible = this.isVisible;

    if (!this.isVisible) return;

    // COCO 키포인트를 관절 위치로 매핑
    // 정규화된 [0,1] 좌표를 원점 중심의 3D 공간으로 변환
    // x: 좌우 (정규화 0-1은 대략 -2m ~ 2m로 매핑)
    // y: 위 (상대적 위치로부터 계산)
    // z: 깊이 (일부 휴리스틱으로부터 도출)
    const kp = keypoints;

    const mapX = (val) => (val - 0.5) * 4;
    const mapZ = (val) => (val - 0.5) * 0.5; // x 오프셋에 따른 미세한 깊이 변화

    // COCO 키포인트로부터 3D 위치를 계산하는 헬퍼
    const kpPos = (idx, defaultY) => {
      const k = kp[idx];
      if (!k || k.confidence < 0.1) return null;
      return {
        x: mapX(k.x),
        y: defaultY !== undefined ? defaultY : (1.75 - k.y * 1.75),
        z: mapZ(k.x) * 0.2
      };
    };

    // 어깨에서 발목까지의 거리를 이용하여 수직 스케일 추정
    const lShoulder = kp[5], lAnkle = kp[15];
    let scale = 1.0;
    if (lShoulder && lAnkle && lShoulder.confidence > 0.2 && lAnkle.confidence > 0.2) {
      const pixelHeight = Math.abs(lAnkle.y - lShoulder.y);
      if (pixelHeight > 0.05) {
        scale = 0.85 / pixelHeight; // 어깨-발목은 스케일링된 약 0.85m임
      }
    }

    const mapY = (val) => {
      // 정규화된 좌표(0=상단, 1=하단)에서 월드 y 좌표로 매핑
      // 가장 낮은 지점(발목)을 찾아 지면 기준으로 사용
      const groundRef = Math.max(
        (kp[15] && kp[15].confidence > 0.2) ? kp[15].y : 0.95,
        (kp[16] && kp[16].confidence > 0.2) ? kp[16].y : 0.95
      );
      return (groundRef - val) * scale * 1.75;
    };

    // 엉덩이 중앙을 신체 중심으로 계산
    const midHipX = this._avgCoord(kp, [11, 12], 'x');
    const midHipY = this._avgCoord(kp, [11, 12], 'y');
    const centerX = midHipX !== null ? mapX(midHipX) : 0;

    // 모든 관절 매핑
    const updateJoint = (name, idx, fallbackY) => {
      const k = kp[idx];
      if (k && k.confidence > 0.1) {
        this.targetPositions[name] = {
          x: mapX(k.x) - centerX,
          y: mapY(k.y),
          z: 0
        };
      }
    };

    // 머리 (코, 눈, 귀의 평균)
    const headX = this._avgCoord(kp, [0, 1, 2, 3, 4], 'x');
    const headY = this._avgCoord(kp, [0, 1, 2, 3, 4], 'y');
    if (headX !== null && headY !== null) {
      this.targetPositions.head = { x: mapX(headX) - centerX, y: mapY(headY) + 0.08, z: 0 };
    }

    // 목 (코와 어깨 중앙 사이)
    const midShoulderX = this._avgCoord(kp, [5, 6], 'x');
    const midShoulderY = this._avgCoord(kp, [5, 6], 'y');
    const noseK = kp[0];
    if (midShoulderX !== null && noseK && noseK.confidence > 0.1) {
      this.targetPositions.neck = {
        x: mapX((midShoulderX + noseK.x) / 2) - centerX,
        y: mapY((midShoulderY + noseK.y) / 2),
        z: 0
      };
    }

    // 가슴 (어깨 중앙)
    if (midShoulderX !== null) {
      this.targetPositions.chest = {
        x: mapX(midShoulderX) - centerX,
        y: mapY(midShoulderY),
        z: 0
      };
    }

    // 척추 (가슴과 골반 사이)
    if (midShoulderX !== null && midHipX !== null) {
      this.targetPositions.spine = {
        x: mapX((midShoulderX + midHipX) / 2) - centerX,
        y: mapY((midShoulderY + midHipY) / 2),
        z: 0
      };
    }

    // 골반
    if (midHipX !== null) {
      this.targetPositions.pelvis = {
        x: mapX(midHipX) - centerX,
        y: mapY(midHipY),
        z: 0
      };
    }

    // 팔과 다리
    updateJoint('left_shoulder', 5);
    updateJoint('right_shoulder', 6);
    updateJoint('left_elbow', 7);
    updateJoint('right_elbow', 8);
    updateJoint('left_wrist', 9);
    updateJoint('right_wrist', 10);
    updateJoint('left_hip', 11);
    updateJoint('right_hip', 12);
    updateJoint('left_knee', 13);
    updateJoint('right_knee', 14);
    updateJoint('left_ankle', 15);
    updateJoint('right_ankle', 16);

    // 모든 위치를 중심 기준으로 조정
    // 전역 위치 오프셋 적용 (방 안에서의 인원 위치)
    // 인체 모델을 월드 좌표로 이동
    this.group.position.x = centerX;
  }

  _avgCoord(keypoints, indices, coord) {
    let sum = 0;
    let count = 0;
    for (const idx of indices) {
      const k = keypoints[idx];
      if (k && k.confidence > 0.1) {
        sum += k[coord];
        count++;
      }
    }
    return count > 0 ? sum / count : null;
  }

  // DensePose 신체 부위 영역 활성화 (parts: 신뢰도가 포함된 부위 ID 배열)
  activateParts(partConfidences) {
    // partConfidences: { partId: confidence, ... }
    for (const [partId, mesh] of Object.entries(this.partMeshes)) {
      const conf = partConfidences[partId] || 0;
      mesh.material.opacity = conf * 0.4;
      // 색 온도: 파랑(낮음) -> 청록 -> 초록 -> 노랑 -> 오렌지(높음)
      const hue = (1 - conf) * 0.55; // 0.55 = 파랑, 0 = 빨강
      mesh.material.color.setHSL(hue, 1.0, 0.5 + conf * 0.2);
    }
  }

  // 부드러운 애니메이션 업데이트 - 매 프레임마다 호출
  update(delta) {
    if (!this.isVisible) return;

    const lerpFactor = 1 - Math.pow(0.001, delta); // 부드러운 지수 보간

    // 관절 위치 보간
    for (const [name, joint] of Object.entries(this.joints)) {
      const target = this.targetPositions[name];
      const current = this.currentPositions[name];
      if (!target) continue;

      current.x += (target.x - current.x) * lerpFactor;
      current.y += (target.y - current.y) * lerpFactor;
      current.z += (target.z - current.z) * lerpFactor;

      joint.position.set(current.x, current.y, current.z);
    }

    // 사지 실린더 업데이트
    for (const limb of Object.values(this.limbs)) {
      const from = this.currentPositions[limb.from];
      const to = this.currentPositions[limb.to];
      if (!from || !to) continue;

      const dir = new THREE.Vector3(to.x - from.x, to.y - from.y, to.z - from.z);
      const length = dir.length();
      if (length < 0.001) continue;

      this._positionLimb(limb.mesh, from, to, length);
    }

    // 뼈대 선 업데이트
    this._updateBoneLines();

    // 신뢰도에 따른 재질 색상 업데이트
    this._updateMaterialColors();
  }

  _updateBoneLines() {
    const posAttr = this._boneLine.geometry.getAttribute('position');
    const arr = posAttr.array;
    let i = 0;

    for (const [fromName, toName] of BodyModel.BONE_CONNECTIONS) {
      const from = this.currentPositions[fromName];
      const to = this.currentPositions[toName];
      if (from && to) {
        arr[i]     = from.x; arr[i + 1] = from.y; arr[i + 2] = from.z;
        arr[i + 3] = to.x;   arr[i + 4] = to.y;   arr[i + 5] = to.z;
      }
      i += 6;
    }
    posAttr.needsUpdate = true;
  }

  _updateMaterialColors() {
    // 신뢰도에 따른 색 온도 조절
    // 낮은 신뢰도 = 차가운 파랑, 높은 신뢰도 = 따뜻한 청록/초록
    const conf = this.confidence;
    const hue = 0.55 - conf * 0.25; // 파랑 -> 청록 -> 초록
    const saturation = 0.8;
    const lightness = 0.35 + conf * 0.2;

    for (const joint of Object.values(this.joints)) {
      if (joint.name !== 'joint-head') {
        joint.material.color.setHSL(hue, saturation, lightness);
        joint.material.emissive.setHSL(hue, saturation, lightness * 0.3);
        joint.material.opacity = 0.5 + conf * 0.5;
      }
    }

    for (const limb of Object.values(this.limbs)) {
      limb.mesh.material.color.setHSL(hue, saturation * 0.9, lightness * 0.9);
      limb.mesh.material.emissive.setHSL(hue, saturation * 0.9, lightness * 0.2);
      limb.mesh.material.opacity = 0.4 + conf * 0.5;
    }

    // 머리
    const headJoint = this.joints.head;
    if (headJoint) {
      headJoint.material.color.setHSL(hue - 0.05, saturation, lightness + 0.1);
      headJoint.material.emissive.setHSL(hue - 0.05, saturation, lightness * 0.4);
      headJoint.material.opacity = 0.6 + conf * 0.4;
    }

    // 뼈대 선 색상
    this._materials.bone.color.setHSL(hue + 0.1, 1.0, 0.5 + conf * 0.2);
    this._materials.bone.opacity = 0.3 + conf * 0.4;
  }

  // 이 인체 모델의 월드 좌표 설정 (다인원 장면용)
  setWorldPosition(x, y, z) {
    this.group.position.set(x, y || 0, z || 0);
  }

  getGroup() {
    return this.group;
  }

  dispose() {
    this.group.traverse((child) => {
      if (child.geometry) child.geometry.dispose();
      if (child.material) {
        if (Array.isArray(child.material)) {
          child.material.forEach(m => m.dispose());
        } else {
          child.material.dispose();
        }
      }
    });
  }
}


// 다중 인체 모델 관리자 (다인원 추적용)
export class BodyModelManager {
  constructor(scene) {
    this.scene = scene;
    this.models = new Map(); // personId -> BodyModel
    this.maxModels = 6;
    this.inactiveTimeout = 3000; // 비활성 모델 제거 전 대기 시간 (ms)
    this.lastSeen = new Map(); // personId -> 타임스탬프
  }

  // 여러 명의 포즈 데이터로 업데이트
  update(personsData, delta) {
    const now = Date.now();

    if (personsData && personsData.length > 0) {
      for (let i = 0; i < Math.min(personsData.length, this.maxModels); i++) {
        const person = personsData[i];
        const personId = person.id || `person_${i}`;

        // 모델 획득 또는 생성
        let model = this.models.get(personId);
        if (!model) {
          model = new BodyModel();
          this.models.set(personId, model);
          this.scene.add(model.getGroup());
        }

        // 모델 업데이트
        if (person.keypoints) {
          model.updateFromKeypoints(person.keypoints, person.confidence);
        }

        // 가능한 경우 DensePose 부위 활성화
        if (person.body_parts) {
          model.activateParts(person.body_parts);
        }

        this.lastSeen.set(personId, now);
      }
    }

    // 모든 모델 애니메이션 실행
    for (const model of this.models.values()) {
      model.update(delta);
    }

    // 오래된 비활성 모델 제거
    for (const [id, lastTime] of this.lastSeen.entries()) {
      if (now - lastTime > this.inactiveTimeout) {
        const model = this.models.get(id);
        if (model) {
          this.scene.remove(model.getGroup());
          model.dispose();
          this.models.delete(id);
          this.lastSeen.delete(id);
        }
      }
    }
  }

  getActiveCount() {
    return this.models.size;
  }

  getAverageConfidence() {
    if (this.models.size === 0) return 0;
    let sum = 0;
    for (const model of this.models.values()) {
      sum += model.confidence;
    }
    return sum / this.models.size;
  }

  dispose() {
    for (const model of this.models.values()) {
      this.scene.remove(model.getGroup());
      model.dispose();
    }
    this.models.clear();
    this.lastSeen.clear();
  }
}
