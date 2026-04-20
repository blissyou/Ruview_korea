// 방 환경(Environment) - WiFi DensePose 3D 시각화
// 그리드 바닥, AP/수신기 마커, 감지 구역, 신뢰도 히트맵을 관리합니다.

export class Environment {
  constructor(scene) {
    this.scene = scene;
    this.group = new THREE.Group();
    this.group.name = 'environment';

    // 방 크기 (단위: 미터)
    this.roomWidth = 8;
    this.roomDepth = 6;
    this.roomHeight = 3;

    // AP(송신기) 및 수신기 위치 설정
    this.accessPoints = [
      { id: 'TX1', pos: [-3.5, 2.5, -2.8], type: 'transmitter' },
      { id: 'TX2', pos: [0, 2.5, -2.8], type: 'transmitter' },
      { id: 'TX3', pos: [3.5, 2.5, -2.8], type: 'transmitter' }
    ];
    this.receivers = [
      { id: 'RX1', pos: [-3.5, 2.5, 2.8], type: 'receiver' },
      { id: 'RX2', pos: [0, 2.5, 2.8], type: 'receiver' },
      { id: 'RX3', pos: [3.5, 2.5, 2.8], type: 'receiver' }
    ];

    // 감지 구역(Detection zones) 설정
    this.zones = [
      { id: 'zone_1', center: [-2, 0, 0], radius: 2, color: 0x0066ff, label: 'Zone 1' },
      { id: 'zone_2', center: [0, 0, 0], radius: 2, color: 0x00cc66, label: 'Zone 2' },
      { id: 'zone_3', center: [2, 0, 0], radius: 2, color: 0xff6600, label: 'Zone 3' }
    ];

    // 신뢰도 히트맵 상태
    this._heatmapData = new Float32Array(20 * 15); // 20x15 그리드
    this._heatmapCells = [];

    // 환경 요소 구축
    this._buildFloor();
    this._buildGrid();
    this._buildWalls();
    this._buildAPMarkers();
    this._buildSignalPaths();
    this._buildDetectionZones();
    this._buildConfidenceHeatmap();

    this.scene.add(this.group);
  }

  _buildFloor() {
    // 어두운 반사 재질의 바닥 생성
    const floorGeom = new THREE.PlaneGeometry(this.roomWidth, this.roomDepth);
    const floorMat = new THREE.MeshPhongMaterial({
      color: 0x0a0a15,
      emissive: 0x050510,
      shininess: 60,
      specular: 0x111122,
      transparent: true,
      opacity: 0.95,
      side: THREE.DoubleSide
    });
    const floor = new THREE.Mesh(floorGeom, floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = 0;
    floor.receiveShadow = true;
    this.group.add(floor);
  }

  _buildGrid() {
    // 바닥의 그리드 선 생성
    const gridGroup = new THREE.Group();
    const gridMat = new THREE.LineBasicMaterial({
      color: 0x1a1a3a,
      transparent: true,
      opacity: 0.4
    });

    const halfW = this.roomWidth / 2;
    const halfD = this.roomDepth / 2;
    const step = 0.5;

    // X축 방향 선들
    for (let z = -halfD; z <= halfD; z += step) {
      const geom = new THREE.BufferGeometry();
      const positions = new Float32Array([-halfW, 0.005, z, halfW, 0.005, z]);
      geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      gridGroup.add(new THREE.Line(geom, gridMat));
    }

    // Z축 방향 선들
    for (let x = -halfW; x <= halfW; x += step) {
      const geom = new THREE.BufferGeometry();
      const positions = new Float32Array([x, 0.005, -halfD, x, 0.005, halfD]);
      geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      gridGroup.add(new THREE.Line(geom, gridMat));
    }

    // 더 밝은 중심선들
    const centerMat = new THREE.LineBasicMaterial({
      color: 0x2233aa,
      transparent: true,
      opacity: 0.25
    });
    const centerX = new THREE.BufferGeometry();
    centerX.setAttribute('position', new THREE.BufferAttribute(
      new Float32Array([-halfW, 0.006, 0, halfW, 0.006, 0]), 3));
    gridGroup.add(new THREE.Line(centerX, centerMat));

    const centerZ = new THREE.BufferGeometry();
    centerZ.setAttribute('position', new THREE.BufferAttribute(
      new Float32Array([0, 0.006, -halfD, 0, 0.006, halfD]), 3));
    gridGroup.add(new THREE.Line(centerZ, centerMat));

    this.group.add(gridGroup);
  }

  _buildWalls() {
    // 방의 경계를 나타내는 은은한 투명 벽 생성
    const wallMat = new THREE.MeshBasicMaterial({
      color: 0x112244,
      transparent: true,
      opacity: 0.06,
      side: THREE.DoubleSide,
      depthWrite: false
    });

    const halfW = this.roomWidth / 2;
    const halfD = this.roomDepth / 2;
    const h = this.roomHeight;

    // 뒤쪽 벽
    const backWall = new THREE.Mesh(new THREE.PlaneGeometry(this.roomWidth, h), wallMat);
    backWall.position.set(0, h / 2, -halfD);
    this.group.add(backWall);

    // 앞쪽 벽 (더 투명하게 처리)
    const frontMat = wallMat.clone();
    frontMat.opacity = 0.03;
    const frontWall = new THREE.Mesh(new THREE.PlaneGeometry(this.roomWidth, h), frontMat);
    frontWall.position.set(0, h / 2, halfD);
    this.group.add(frontWall);

    // 측면 벽들
    const leftWall = new THREE.Mesh(new THREE.PlaneGeometry(this.roomDepth, h), wallMat);
    leftWall.rotation.y = Math.PI / 2;
    leftWall.position.set(-halfW, h / 2, 0);
    this.group.add(leftWall);

    const rightWall = new THREE.Mesh(new THREE.PlaneGeometry(this.roomDepth, h), wallMat);
    rightWall.rotation.y = -Math.PI / 2;
    rightWall.position.set(halfW, h / 2, 0);
    this.group.add(rightWall);

    // 벽 테두리 선
    const edgeMat = new THREE.LineBasicMaterial({
      color: 0x334466,
      transparent: true,
      opacity: 0.3
    });
    const edges = [
      // 바닥 테두리
      [-halfW, 0, -halfD, halfW, 0, -halfD],
      [halfW, 0, -halfD, halfW, 0, halfD],
      [halfW, 0, halfD, -halfW, 0, halfD],
      [-halfW, 0, halfD, -halfW, 0, -halfD],
      // 천장 테두리
      [-halfW, h, -halfD, halfW, h, -halfD],
      [halfW, h, -halfD, halfW, h, halfD],
      [-halfW, h, halfD, -halfW, h, -halfD],
      // 수직 기둥 테두리
      [-halfW, 0, -halfD, -halfW, h, -halfD],
      [halfW, 0, -halfD, halfW, h, -halfD],
      [-halfW, 0, halfD, -halfW, h, halfD],
      [halfW, 0, halfD, halfW, h, halfD]
    ];

    for (const e of edges) {
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(e), 3));
      this.group.add(new THREE.Line(geom, edgeMat));
    }
  }

  _buildAPMarkers() {
    this._apMeshes = [];
    this._rxMeshes = [];

    // 송신기(TX) 마커: 파란색 작은 피라미드/원뿔 모양
    const txGeom = new THREE.ConeGeometry(0.12, 0.25, 4);
    const txMat = new THREE.MeshPhongMaterial({
      color: 0x0088ff,
      emissive: 0x003366,
      emissiveIntensity: 0.5,
      transparent: true,
      opacity: 0.9
    });

    for (const ap of this.accessPoints) {
      const mesh = new THREE.Mesh(txGeom, txMat.clone());
      mesh.position.set(...ap.pos);
      mesh.rotation.z = Math.PI; // 아래쪽을 향하도록 설정
      mesh.castShadow = true;
      mesh.name = `ap-${ap.id}`;
      this.group.add(mesh);
      this._apMeshes.push(mesh);

      // 각 AP 위치에 작은 포인트 조명 추가
      const light = new THREE.PointLight(0x0066ff, 0.3, 4);
      light.position.set(...ap.pos);
      this.group.add(light);

      // 라벨 생성
      const label = this._createLabel(ap.id, 0x0088ff);
      label.position.set(ap.pos[0], ap.pos[1] + 0.3, ap.pos[2]);
      this.group.add(label);
    }

    // 수신기(RX) 마커: 초록색 역원뿔 모양
    const rxGeom = new THREE.ConeGeometry(0.12, 0.25, 4);
    const rxMat = new THREE.MeshPhongMaterial({
      color: 0x00cc44,
      emissive: 0x004422,
      emissiveIntensity: 0.5,
      transparent: true,
      opacity: 0.9
    });

    for (const rx of this.receivers) {
      const mesh = new THREE.Mesh(rxGeom, rxMat.clone());
      mesh.position.set(...rx.pos);
      mesh.castShadow = true;
      mesh.name = `rx-${rx.id}`;
      this.group.add(mesh);
      this._rxMeshes.push(mesh);

      // 작은 포인트 조명 추가
      const light = new THREE.PointLight(0x00cc44, 0.2, 3);
      light.position.set(...rx.pos);
      this.group.add(light);

      // 라벨 생성
      const label = this._createLabel(rx.id, 0x00cc44);
      label.position.set(rx.pos[0], rx.pos[1] + 0.3, rx.pos[2]);
      this.group.add(label);
    }
  }

  _buildSignalPaths() {
    // WiFi 신호 경로를 나타내는 각 TX에서 각 RX로의 점선들
    this._signalLines = [];
    const lineMat = new THREE.LineDashedMaterial({
      color: 0x1133aa,
      transparent: true,
      opacity: 0.15,
      dashSize: 0.15,
      gapSize: 0.1,
      linewidth: 1
    });

    for (const tx of this.accessPoints) {
      for (const rx of this.receivers) {
        const geom = new THREE.BufferGeometry();
        const positions = new Float32Array([...tx.pos, ...rx.pos]);
        geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        const line = new THREE.Line(geom, lineMat.clone());
        line.computeLineDistances();
        this.group.add(line);
        this._signalLines.push(line);
      }
    }
  }

  _buildDetectionZones() {
    this._zoneMeshes = {};

    for (const zone of this.zones) {
      const zoneGroup = new THREE.Group();
      zoneGroup.name = `zone-${zone.id}`;

      // 바닥의 구역 원형 테두리
      const circleGeom = new THREE.RingGeometry(zone.radius * 0.95, zone.radius, 48);
      const circleMat = new THREE.MeshBasicMaterial({
        color: zone.color,
        transparent: true,
        opacity: 0.12,
        side: THREE.DoubleSide,
        depthWrite: false
      });
      const circle = new THREE.Mesh(circleGeom, circleMat);
      circle.rotation.x = -Math.PI / 2;
      circle.position.set(zone.center[0], 0.01, zone.center[2]);
      zoneGroup.add(circle);

      // 구역 내부 채우기
      const fillGeom = new THREE.CircleGeometry(zone.radius * 0.95, 48);
      const fillMat = new THREE.MeshBasicMaterial({
        color: zone.color,
        transparent: true,
        opacity: 0.04,
        side: THREE.DoubleSide,
        depthWrite: false
      });
      const fill = new THREE.Mesh(fillGeom, fillMat);
      fill.rotation.x = -Math.PI / 2;
      fill.position.set(zone.center[0], 0.008, zone.center[2]);
      zoneGroup.add(fill);

      // 구역 라벨
      const label = this._createLabel(zone.label, zone.color);
      label.position.set(zone.center[0], 0.15, zone.center[2] + zone.radius + 0.2);
      label.scale.set(1.0, 0.25, 1);
      zoneGroup.add(label);

      this.group.add(zoneGroup);
      this._zoneMeshes[zone.id] = { group: zoneGroup, circle, fill, circleMat, fillMat };
    }
  }

  _buildConfidenceHeatmap() {
    // 방 전체의 감지 신뢰도를 보여주는 지면 히트맵 생성
    const cols = 20;
    const rows = 15;
    const cellW = this.roomWidth / cols;
    const cellD = this.roomDepth / rows;
    const cellGeom = new THREE.PlaneGeometry(cellW * 0.95, cellD * 0.95);

    this._heatmapGroup = new THREE.Group();
    this._heatmapGroup.position.y = 0.003;

    for (let r = 0; r < rows; r++) {
      const rowCells = [];
      for (let c = 0; c < cols; c++) {
        const mat = new THREE.MeshBasicMaterial({
          color: 0x000000,
          transparent: true,
          opacity: 0,
          side: THREE.DoubleSide,
          depthWrite: false
        });
        const cell = new THREE.Mesh(cellGeom, mat);
        cell.rotation.x = -Math.PI / 2;
        cell.position.set(
          (c + 0.5) * cellW - this.roomWidth / 2,
          0,
          (r + 0.5) * cellD - this.roomDepth / 2
        );
        this._heatmapGroup.add(cell);
        rowCells.push(cell);
      }
      this._heatmapCells.push(rowCells);
    }

    this.group.add(this._heatmapGroup);
  }

  _createLabel(text, color) {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    canvas.width = 128;
    canvas.height = 32;

    ctx.font = 'bold 14px monospace';
    ctx.fillStyle = '#' + new THREE.Color(color).getHexString();
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, canvas.width / 2, canvas.height / 2);

    const texture = new THREE.CanvasTexture(canvas);
    const mat = new THREE.SpriteMaterial({
      map: texture,
      transparent: true,
      depthWrite: false
    });
    return new THREE.Sprite(mat);
  }

  // 구역 점유 표시 업데이트
  // zoneOccupancy: { zone_1: count, zone_2: count, ... }
  updateZoneOccupancy(zoneOccupancy) {
    if (!zoneOccupancy) return;

    for (const [zoneId, meshes] of Object.entries(this._zoneMeshes)) {
      const count = zoneOccupancy[zoneId] || 0;
      const isOccupied = count > 0;

      // 점유된 구역을 더 밝게 표시
      meshes.circleMat.opacity = isOccupied ? 0.25 : 0.08;
      meshes.fillMat.opacity = isOccupied ? 0.10 : 0.03;
    }
  }

  // 감지 데이터로부터 신뢰도 히트맵 업데이트
  // confidenceMap: 2D 배열 또는 [0,1] 신뢰도 값들의 평탄화된 배열
  updateConfidenceHeatmap(confidenceMap) {
    if (!confidenceMap) return;
    const rows = this._heatmapCells.length;
    const cols = this._heatmapCells[0]?.length || 0;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const val = Array.isArray(confidenceMap)
          ? (Array.isArray(confidenceMap[r]) ? confidenceMap[r][c] : confidenceMap[idx])
          : (confidenceMap[idx] || 0);

        const cell = this._heatmapCells[r][c];
        if (val > 0.01) {
          // 색 온도: 파랑(낮음) -> 초록(중간) -> 빨강(높음)
          cell.material.color.setHSL(0.6 - val * 0.6, 1.0, 0.3 + val * 0.3);
          cell.material.opacity = val * 0.3;
        } else {
          cell.material.opacity = 0;
        }
      }
    }
  }

  // 주어진 위치들을 중심으로 하는 데모용 신뢰도 히트맵 생성
  static generateDemoHeatmap(personPositions, cols, rows, roomWidth, roomDepth) {
    const map = new Float32Array(cols * rows);
    const cellW = roomWidth / cols;
    const cellD = roomDepth / rows;

    for (const pos of (personPositions || [])) {
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const cx = (c + 0.5) * cellW - roomWidth / 2;
          const cz = (r + 0.5) * cellD - roomDepth / 2;
          const dx = cx - (pos.x || 0);
          const dz = cz - (pos.z || 0);
          const dist = Math.sqrt(dx * dx + dz * dz);
          const conf = Math.exp(-dist * dist * 0.5) * (pos.confidence || 0.8);
          map[r * cols + c] = Math.max(map[r * cols + c], conf);
        }
      }
    }
    return map;
  }

  // AP 및 RX 마커 애니메이션 (미세한 맥동 효과)
  update(delta, elapsed) {
    // AP 마커 맥동
    for (const mesh of this._apMeshes) {
      const pulse = 0.9 + Math.sin(elapsed * 2) * 0.1;
      mesh.scale.setScalar(pulse);
      mesh.material.emissiveIntensity = 0.3 + Math.sin(elapsed * 3) * 0.15;
    }

    // RX 마커 맥동
    for (const mesh of this._rxMeshes) {
      const pulse = 0.9 + Math.sin(elapsed * 2 + Math.PI) * 0.1;
      mesh.scale.setScalar(pulse);
      mesh.material.emissiveIntensity = 0.3 + Math.sin(elapsed * 3 + Math.PI) * 0.15;
    }

    // 신호 경로의 은은한 애니메이션
    for (const line of this._signalLines) {
      line.material.opacity = 0.08 + Math.sin(elapsed * 1.5) * 0.05;
    }
  }

  getGroup() {
    return this.group;
  }

  dispose() {
    this.group.traverse((child) => {
      if (child.geometry) child.geometry.dispose();
      if (child.material) {
        if (child.material.map) child.material.map.dispose();
        child.material.dispose();
      }
    });
    this.scene.remove(this.group);
  }
}
