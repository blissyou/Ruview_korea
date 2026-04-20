// WiFi-DensePose UI를 위한 포즈 렌더러(Pose Renderer) 유틸리티

export class PoseRenderer {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.config = {
      // 렌더링 모드
      mode: 'skeleton', // 'skeleton', 'keypoints', 'heatmap', 'dense'
      
      // 시각 설정
      showKeypoints: true,
      showSkeleton: true,
      showBoundingBox: false,
      showConfidence: true,
      showZones: true,
      showDebugInfo: false,
      
      // 색상 설정
      skeletonColor: '#00ff00',
      keypointColor: '#ff0000',
      boundingBoxColor: '#0000ff',
      confidenceColor: '#ffffff',
      zoneColor: '#ffff00',
      
      // 크기 설정
      keypointRadius: 4,
      skeletonWidth: 2,
      boundingBoxWidth: 2,
      fontSize: 12,
      
      // 임계값 설정
      confidenceThreshold: 0.3,
      keypointConfidenceThreshold: 0.1,
      
      // 성능 설정
      enableSmoothing: true,
      maxFps: 30,
      
      ...options
    };
    
    this.logger = this.createLogger();
    this.performanceMetrics = {
      frameCount: 0,
      lastFrameTime: 0,
      averageFps: 0,
      renderTime: 0
    };
    
    // 포즈 스켈레톤 연결 정보 (COCO 형식, 0부터 시작하는 인덱스)
    this.skeletonConnections = [
      [15, 13], [13, 11], [16, 14], [14, 12], [11, 12], // 머리 및 골반 연결
      [5, 11], [6, 12], [5, 6], // 몸통
      [5, 7], [6, 8], [7, 9], [8, 10], // 팔
      [11, 13], [12, 14], [13, 15], [14, 16] // 다리
    ];
    
    // 클라이언트 사이드 키포인트 스무딩: 지터(jitter)를 줄이기 위해 프레임 간 선형 보간(lerp) 적용.
    // 인원 인덱스 → 각 키포인트의 {x, y} 배열 매핑.
    this._smoothedKeypoints = new Map();
    this._lerpAlpha = 0.25; // 0 = 정지, 1 = 즉시 반영 (스무딩 없음)

    // 렌더링 컨텍스트 초기화
    this.initializeContext();
  }

  // 대상 값을 향한 선형 보간 계산
  _lerp(current, target, alpha) {
    return current + (target - current) * alpha;
  }

  // 특정 인원에 대한 스무딩된 키포인트 위치 획득
  _getSmoothedKeypoints(personIdx, keypoints) {
    if (!this.config.enableSmoothing || !keypoints || keypoints.length === 0) {
      return keypoints;
    }

    let prev = this._smoothedKeypoints.get(personIdx);
    if (!prev || prev.length !== keypoints.length) {
      // 첫 프레임이거나 키포인트 수가 변경된 경우 초기화
      prev = keypoints.map(kp => ({ x: kp.x, y: kp.y, z: kp.z || 0, confidence: kp.confidence, name: kp.name }));
      this._smoothedKeypoints.set(personIdx, prev);
      return keypoints;
    }

    const alpha = this._lerpAlpha;
    const smoothed = keypoints.map((kp, i) => ({
      ...kp,
      x: this._lerp(prev[i].x, kp.x, alpha),
      y: this._lerp(prev[i].y, kp.y, alpha),
    }));

    // 저장된 위치 업데이트
    this._smoothedKeypoints.set(personIdx, smoothed.map(kp => ({ x: kp.x, y: kp.y, z: kp.z || 0, confidence: kp.confidence, name: kp.name })));

    return smoothed;
  }

  createLogger() {
    return {
      debug: (...args) => console.debug('[RENDERER-DEBUG]', new Date().toISOString(), ...args),
      info: (...args) => console.info('[RENDERER-INFO]', new Date().toISOString(), ...args),
      warn: (...args) => console.warn('[RENDERER-WARN]', new Date().toISOString(), ...args),
      error: (...args) => console.error('[RENDERER-ERROR]', new Date().toISOString(), ...args)
    };
  }

  initializeContext() {
    this.ctx.imageSmoothingEnabled = this.config.enableSmoothing;
    this.ctx.font = `${this.config.fontSize}px Arial`;
    this.ctx.textAlign = 'left';
    this.ctx.textBaseline = 'top';
  }

  // 메인 렌더링 메서드
  render(poseData, metadata = {}) {
    const startTime = performance.now();
    
    try {
      // 캔버스 초기화
      this.clearCanvas();
      
      console.log('🎨 [RENDERER] 포즈 데이터 렌더링 중:', poseData);
      
      if (!poseData || !poseData.persons) {
        console.log('⚠️ [RENDERER] 포즈 데이터 또는 인원 배열이 없음');
        this.renderNoDataMessage();
        return;
      }
      
      console.log(`👥 [RENDERER] 렌더링할 인원 ${poseData.persons.length}명 발견`);

      // 설정된 모드에 따라 렌더링 실행
      switch (this.config.mode) {
        case 'skeleton':
          this.renderSkeletonMode(poseData, metadata);
          break;
        case 'keypoints':
          this.renderKeypointsMode(poseData, metadata);
          break;
        case 'heatmap':
          this.renderHeatmapMode(poseData, metadata);
          break;
        case 'dense':
          this.renderDenseMode(poseData, metadata);
          break;
        default:
          this.renderSkeletonMode(poseData, metadata);
      }

      // 활성화된 경우 디버그 정보 렌더링
      if (this.config.showDebugInfo) {
        this.renderDebugInfo(poseData, metadata);
      }

      // 성능 지표 업데이트
      this.updatePerformanceMetrics(startTime);
      
    } catch (error) {
      this.logger.error('렌더링 오류', { error: error.message });
      this.renderErrorMessage(error.message);
    }
  }

  clearCanvas() {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    
    // 선택 사항: 배경색 추가
    if (this.config.backgroundColor) {
      this.ctx.fillStyle = this.config.backgroundColor;
      this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    }
  }

  // 스켈레톤 렌더링 모드
  renderSkeletonMode(poseData, metadata) {
    const persons = poseData.persons || [];
    
    console.log(`🦴 [RENDERER] 스켈레톤 모드: ${persons.length}명 처리 중`);
    
    persons.forEach((person, index) => {
      console.log(`👤 [RENDERER] 인원 ${index}:`, person);
      
      if (person.confidence < this.config.confidenceThreshold) {
        console.log(`❌ [RENDERER] 인원 ${index} 건너뜀 - 낮은 신뢰도: ${person.confidence} < ${this.config.confidenceThreshold}`);
        return; // 낮은 신뢰도의 탐지 결과는 무시
      }

      // 시각적 지터를 줄이기 위해 클라이언트 사이드 선형 보간 스무딩 적용
      const smoothedKps = this._getSmoothedKeypoints(index, person.keypoints);

      // 스켈레톤 연결선 렌더링
      if (this.config.showSkeleton && smoothedKps) {
        this.renderSkeleton(smoothedKps, person.confidence);
      }

      // 키포인트 점 렌더링
      if (this.config.showKeypoints && smoothedKps) {
        this.renderKeypoints(smoothedKps, person.confidence);
      }

      // 바운딩 박스 렌더링
      if (this.config.showBoundingBox && person.bbox) {
        console.log(`📦 [RENDERER] 인원 ${index}의 바운딩 박스 렌더링 중`);
        this.renderBoundingBox(person.bbox, person.confidence, index);
      }

      // 신뢰도 점수 표시
      if (this.config.showConfidence) {
        console.log(`📊 [RENDERER] 인원 ${index}의 신뢰도 점수 표시 중`);
        this.renderConfidenceScore(person, index);
      }
    });

    // 사용 가능한 경우 구역 정보 렌더링
    if (this.config.showZones && poseData.zone_summary) {
      this.renderZones(poseData.zone_summary);
    }
  }

  // 키포인트 전용 모드 — 스켈레톤 선 없이 라벨이 포함된 큰 유색 점 표시
  renderKeypointsMode(poseData, metadata) {
    const persons = poseData.persons || [];

    persons.forEach((person, index) => {
      if (person.confidence >= this.config.confidenceThreshold && person.keypoints) {
        this.renderKeypoints(person.keypoints, person.confidence, true);

        // 바운딩 박스 렌더링
        if (this.config.showBoundingBox && person.bbox) {
          this.renderBoundingBox(person.bbox, person.confidence, index);
        }
        if (this.config.showConfidence) {
          this.renderConfidenceScore(person, index);
        }
      }
    });

    if (this.config.showZones && poseData.zone_summary) {
      this.renderZones(poseData.zone_summary);
    }
  }

  // 히트맵 렌더링 모드 — 각 키포인트 주변에 가우시안 블롭(blob) 생성
  renderHeatmapMode(poseData, metadata) {
    const persons = poseData.persons || [];

    persons.forEach((person, personIdx) => {
      if (person.confidence < this.config.confidenceThreshold || !person.keypoints) return;

      const hue = (personIdx * 60) % 360; // 인원별로 다른 색조 부여

      person.keypoints.forEach((kp) => {
        if (kp.confidence <= this.config.keypointConfidenceThreshold) return;

        const cx = this.scaleX(kp.x);
        const cy = this.scaleY(kp.y);
        const radius = 30 + kp.confidence * 20;

        const grad = this.ctx.createRadialGradient(cx, cy, 0, cx, cy, radius);
        grad.addColorStop(0, `hsla(${hue}, 100%, 55%, ${kp.confidence * 0.7})`);
        grad.addColorStop(0.5, `hsla(${hue}, 100%, 45%, ${kp.confidence * 0.3})`);
        grad.addColorStop(1, `hsla(${hue}, 100%, 40%, 0)`);

        this.ctx.fillStyle = grad;
        this.ctx.fillRect(cx - radius, cy - radius, radius * 2, radius * 2);
      });

      // 관절 연결 확인을 위한 가벼운 스켈레톤 오버레이
      if (person.keypoints) {
        this.ctx.globalAlpha = 0.25;
        this.renderSkeleton(person.keypoints, person.confidence);
        this.ctx.globalAlpha = 1.0;
      }

      if (this.config.showConfidence) {
        this.renderConfidenceScore(person, personIdx);
      }
    });

    if (this.config.showZones && poseData.zone_summary) {
      this.renderZones(poseData.zone_summary);
    }
  }

  // 덴스(Dense) 포즈 렌더링 모드 — 색상이 채워진 다각형으로 신체 영역 세분화 표시
  renderDenseMode(poseData, metadata) {
    const persons = poseData.persons || [];

    // 신체 부위 그룹: [이름, 키포인트들, 색상]
    const bodyParts = [
      { name: 'head',      kps: [0, 1, 2, 3, 4],           color: 'rgba(255, 100, 100, 0.4)' },
      { name: 'torso',     kps: [5, 6, 12, 11],             color: 'rgba(100, 200, 255, 0.4)' },
      { name: 'left_arm',  kps: [5, 7, 9],                  color: 'rgba(100, 255, 150, 0.4)' },
      { name: 'right_arm', kps: [6, 8, 10],                 color: 'rgba(255, 200, 100, 0.4)' },
      { name: 'left_leg',  kps: [11, 13, 15],               color: 'rgba(200, 100, 255, 0.4)' },
      { name: 'right_leg', kps: [12, 14, 16],               color: 'rgba(255, 255, 100, 0.4)' },
    ];

    persons.forEach((person, personIdx) => {
      if (person.confidence < this.config.confidenceThreshold || !person.keypoints) return;

      const kps = this._getSmoothedKeypoints(personIdx, person.keypoints);

      bodyParts.forEach((part) => {
        // 해당 신체 부위에 유효한 키포인트들 수집
        const points = part.kps
          .filter(i => kps[i] && kps[i].confidence > this.config.keypointConfidenceThreshold)
          .map(i => ({ x: this.scaleX(kps[i].x), y: this.scaleY(kps[i].y) }));

        if (points.length < 2) return;

        // 관절 주변에 패딩을 주어 영역을 채움
        this.ctx.fillStyle = part.color;
        this.ctx.strokeStyle = part.color.replace('0.4', '0.7');
        this.ctx.lineWidth = 8;
        this.ctx.lineJoin = 'round';
        this.ctx.lineCap = 'round';

        // 두꺼운 선을 "영역"으로 그림
        this.ctx.beginPath();
        this.ctx.moveTo(points[0].x, points[0].y);
        for (let i = 1; i < points.length; i++) {
          this.ctx.lineTo(points[i].x, points[i].y);
        }
        this.ctx.stroke();

        // 각 관절에 원을 그려 영역을 넓힘
        points.forEach(p => {
          this.ctx.beginPath();
          this.ctx.arc(p.x, p.y, 10, 0, Math.PI * 2);
          this.ctx.fill();
        });
      });

      // 상단에 은은한 키포인트 점 표시
      this.renderKeypoints(kps, person.confidence, false);

      if (this.config.showConfidence) {
        this.renderConfidenceScore(person, personIdx);
      }
    });

    if (this.config.showZones && poseData.zone_summary) {
      this.renderZones(poseData.zone_summary);
    }
  }

  // 스켈레톤 연결선 렌더링
  renderSkeleton(keypoints, confidence) {
    this.skeletonConnections.forEach(([pointA, pointB]) => {
      const keypointA = keypoints[pointA];
      const keypointB = keypoints[pointB];

      if (keypointA && keypointB && 
          keypointA.confidence > this.config.keypointConfidenceThreshold &&
          keypointB.confidence > this.config.keypointConfidenceThreshold) {
        
        const x1 = this.scaleX(keypointA.x);
        const y1 = this.scaleY(keypointA.y);
        const x2 = this.scaleX(keypointB.x);
        const y2 = this.scaleY(keypointB.y);

        // 두 키포인트의 평균으로 선 신뢰도 계산
        const lineConfidence = (keypointA.confidence + keypointB.confidence) / 2;
        
        // 신뢰도에 따른 가변 선 너비 설정
        const lineWidth = this.config.skeletonWidth + (lineConfidence - 0.5) * 2;
        this.ctx.lineWidth = Math.max(1, Math.min(4, lineWidth));
        
        // 선을 따라 그라데이션 생성
        const gradient = this.ctx.createLinearGradient(x1, y1, x2, y2);
        const colorA = this.addAlphaToColor(this.config.skeletonColor, keypointA.confidence);
        const colorB = this.addAlphaToColor(this.config.skeletonColor, keypointB.confidence);
        gradient.addColorStop(0, colorA);
        gradient.addColorStop(1, colorB);
        
        this.ctx.strokeStyle = gradient;
        this.ctx.globalAlpha = Math.min(confidence * 1.2, 1.0);
        
        // 고신뢰도 연결에 대해 은은한 발광(glow) 효과 추가
        if (lineConfidence > 0.8) {
          this.ctx.shadowColor = this.config.skeletonColor;
          this.ctx.shadowBlur = 3;
        }

        this.ctx.beginPath();
        this.ctx.moveTo(x1, y1);
        this.ctx.lineTo(x2, y2);
        this.ctx.stroke();
        
        // 그림자 효과 초기화
        this.ctx.shadowBlur = 0;
      }
    });

    this.ctx.globalAlpha = 1.0;
  }

  // 키포인트 점 렌더링
  renderKeypoints(keypoints, confidence, enhancedMode = false) {
    keypoints.forEach((keypoint, index) => {
      if (keypoint.confidence > this.config.keypointConfidenceThreshold) {
        const x = this.scaleX(keypoint.x);
        const y = this.scaleY(keypoint.y);
        
        // 신뢰도 및 키포인트 중요도에 따른 반경 계산
        const baseRadius = this.config.keypointRadius;
        const confidenceRadius = baseRadius + (keypoint.confidence - 0.5) * 2;
        const radius = Math.max(2, Math.min(8, confidenceRadius));
        
        // 키포인트 유형 또는 신뢰도에 따른 색상 설정
        if (enhancedMode) {
          this.ctx.fillStyle = this.getKeypointColor(index, keypoint.confidence);
        } else {
          this.ctx.fillStyle = this.config.keypointColor;
        }
        
        // 고신뢰도 키포인트에 대해 발광 효과 추가
        if (keypoint.confidence > 0.8) {
          this.ctx.shadowColor = this.ctx.fillStyle;
          this.ctx.shadowBlur = 6;
          this.ctx.shadowOffsetX = 0;
          this.ctx.shadowOffsetY = 0;
        }
        
        this.ctx.globalAlpha = Math.min(1.0, keypoint.confidence + 0.3);
        
        // 그라데이션이 적용된 키포인트 그리기
        const gradient = this.ctx.createRadialGradient(x, y, 0, x, y, radius);
        gradient.addColorStop(0, this.ctx.fillStyle);
        gradient.addColorStop(1, this.addAlphaToColor(this.ctx.fillStyle, 0.3));
        this.ctx.fillStyle = gradient;
        
        this.ctx.beginPath();
        this.ctx.arc(x, y, radius, 0, 2 * Math.PI);
        this.ctx.fill();
        
        // 그림자 효과 초기화
        this.ctx.shadowBlur = 0;

        // 강화 모드에서 디버그 정보 활성화 시 키포인트 라벨 추가
        if (enhancedMode && this.config.showDebugInfo) {
          this.ctx.fillStyle = this.config.confidenceColor;
          this.ctx.font = '10px Arial';
          this.ctx.fillText(`${index}`, x + radius + 2, y - radius);
        }
      }
    });

    this.ctx.globalAlpha = 1.0;
  }

  // 바운딩 박스 렌더링
  renderBoundingBox(bbox, confidence, personIndex) {
    const x = this.scaleX(bbox.x);
    const y = this.scaleY(bbox.y);
    const x2 = this.scaleX(bbox.x + bbox.width);
    const y2 = this.scaleY(bbox.y + bbox.height);
    const width = x2 - x;
    const height = y2 - y;

    this.ctx.strokeStyle = this.config.boundingBoxColor;
    this.ctx.lineWidth = this.config.boundingBoxWidth;
    this.ctx.globalAlpha = confidence;

    this.ctx.strokeRect(x, y, width, height);

    // 인원 라벨 추가
    this.ctx.fillStyle = this.config.boundingBoxColor;
    this.ctx.fillText(`인원 ${personIndex + 1}`, x, y - 15);

    this.ctx.globalAlpha = 1.0;
  }

  // 신뢰도 점수 표시
  renderConfidenceScore(person, index) {
    let x, y;
    
    if (person.bbox) {
      x = this.scaleX(person.bbox.x);
      y = this.scaleY(person.bbox.y + person.bbox.height) + 5;
    } else if (person.keypoints && person.keypoints.length > 0) {
      // 사용 가능한 첫 번째 키포인트 위치 사용
      const firstKeypoint = person.keypoints.find(kp => kp.confidence > 0);
      if (firstKeypoint) {
        x = this.scaleX(firstKeypoint.x);
        y = this.scaleY(firstKeypoint.y) + 20;
      } else {
        x = 10;
        y = 30 + (index * 20);
      }
    } else {
      x = 10;
      y = 30 + (index * 20);
    }

    this.ctx.fillStyle = this.config.confidenceColor;
    this.ctx.fillText(`신뢰도: ${(person.confidence * 100).toFixed(1)}%`, x, y);
  }

  // 구역 정보 렌더링
  renderZones(zoneSummary) {
    Object.entries(zoneSummary).forEach(([zoneId, count], index) => {
      const y = 10 + (index * 20);
      
      this.ctx.fillStyle = this.config.zoneColor;
      this.ctx.fillText(`구역 ${zoneId}: ${count}명`, 10, y);
    });
  }

  // 디버그 정보 렌더링
  renderDebugInfo(poseData, metadata) {
    const debugInfo = [
      `프레임: ${poseData.frame_id || 'N/A'}`,
      `타임스탬프: ${poseData.timestamp || 'N/A'}`,
      `인원수: ${poseData.persons?.length || 0}`,
      `처리시간: ${poseData.processing_time_ms || 0}ms`,
      `FPS: ${this.performanceMetrics.averageFps.toFixed(1)}`,
      `렌더링: ${this.performanceMetrics.renderTime.toFixed(1)}ms`
    ];

    const startY = this.canvas.height - (debugInfo.length * 15) - 10;
    
    this.ctx.fillStyle = 'rgba(0, 0, 0, 0.7)';
    this.ctx.fillRect(5, startY - 5, 200, debugInfo.length * 15 + 10);
    
    this.ctx.fillStyle = '#ffffff';
    debugInfo.forEach((info, index) => {
      this.ctx.fillText(info, 10, startY + (index * 15));
    });
  }

  // 에러 메시지 렌더링
  renderErrorMessage(message) {
    this.ctx.fillStyle = '#ff0000';
    this.ctx.font = '16px Arial';
    this.ctx.textAlign = 'center';
    this.ctx.fillText(
      `렌더링 에러: ${message}`, 
      this.canvas.width / 2, 
      this.canvas.height / 2
    );
    this.ctx.textAlign = 'left';
    this.ctx.font = `${this.config.fontSize}px Arial`;
  }

  // 데이터 없음 메시지 렌더링
  renderNoDataMessage() {
    this.ctx.fillStyle = '#888888';
    this.ctx.font = '16px Arial';
    this.ctx.textAlign = 'center';
    this.ctx.fillText(
      '사용 가능한 포즈 데이터가 없습니다', 
      this.canvas.width / 2, 
      this.canvas.height / 2
    );
    this.ctx.fillText(
      '테스트 포즈를 보려면 "데모"를 클릭하세요', 
      this.canvas.width / 2, 
      this.canvas.height / 2 + 25
    );
    this.ctx.textAlign = 'left';
    this.ctx.font = `${this.config.fontSize}px Arial`;
  }

  // 캔버스 작동 여부 확인을 위한 테스트 도형 렌더링
  renderTestShape() {
    console.log('🔧 [RENDERER] 테스트 도형 렌더링 중');
    this.clearCanvas();
    
    // 테스트 사각형 그리기
    this.ctx.fillStyle = '#ff0000';
    this.ctx.fillRect(50, 50, 100, 100);
    
    // 테스트 원 그리기
    this.ctx.fillStyle = '#00ff00';
    this.ctx.beginPath();
    this.ctx.arc(250, 100, 50, 0, 2 * Math.PI);
    this.ctx.fill();
    
    // 테스트 텍스트 그리기
    this.ctx.fillStyle = '#0000ff';
    this.ctx.font = '16px Arial';
    this.ctx.fillText('캔버스 테스트', 50, 200);
    
    console.log('✅ [RENDERER] 테스트 도형 렌더링 완료');
  }

  // 유틸리티 메서드들
  scaleX(x) {
    // x가 이미 픽셀 좌표(> 1)인 경우, 0-800 범위라고 가정
    // x가 정규화된 값(0-1)인 경우, 캔버스 너비에 맞게 스케일링
    if (x > 1) {
      // 원본 이미지 너비를 800픽셀로 가정
      return (x / 800) * this.canvas.width;
    } else {
      return x * this.canvas.width;
    }
  }

  scaleY(y) {
    // y가 이미 픽셀 좌표(> 1)인 경우, 0-600 범위라고 가정
    // y가 정규화된 값(0-1)인 경우, 캔버스 높이에 맞게 스케일링
    if (y > 1) {
      // 원본 이미지 높이를 600픽셀로 가정
      return (y / 600) * this.canvas.height;
    } else {
      return y * this.canvas.height;
    }
  }

  getKeypointColor(index, confidence) {
    // 신체 부위에 기반한 색상 팔레트
    const colors = [
      '#ff0000', '#ff4500', '#ffa500', '#ffff00', '#adff2f', // 머리/목
      '#00ff00', '#00ff7f', '#00ffff', '#0080ff', '#0000ff', // 몸통
      '#4000ff', '#8000ff', '#ff00ff', '#ff0080', '#ff0040', // 팔
      '#ff8080', '#ffb380', '#ffe680'  // 다리
    ];
    
    const color = colors[index % colors.length];
    const alpha = Math.floor(confidence * 255).toString(16).padStart(2, '0');
    return color + alpha;
  }

  addAlphaToColor(color, alpha) {
    // 16진수 색상을 rgba로 변환
    if (color.startsWith('#')) {
      const hex = color.slice(1);
      const r = parseInt(hex.slice(0, 2), 16);
      const g = parseInt(hex.slice(2, 4), 16);
      const b = parseInt(hex.slice(4, 6), 16);
      return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }
    // 이미 rgba인 경우 alpha 값 수정
    if (color.startsWith('rgba')) {
      return color.replace(/[\d\.]+\)$/g, `${alpha})`);
    }
    // rgb인 경우 rgba로 변환
    if (color.startsWith('rgb')) {
      return color.replace('rgb', 'rgba').replace(')', `, ${alpha})`);
    }
    return color;
  }

  updatePerformanceMetrics(startTime) {
    const currentTime = performance.now();
    this.performanceMetrics.renderTime = currentTime - startTime;
    this.performanceMetrics.frameCount++;

    if (this.performanceMetrics.lastFrameTime > 0) {
      const deltaTime = currentTime - this.performanceMetrics.lastFrameTime;
      const fps = 1000 / deltaTime;
      
      // 지수 이동 평균(EMA)을 사용하여 평균 FPS 업데이트
      if (this.performanceMetrics.averageFps === 0) {
        this.performanceMetrics.averageFps = fps;
      } else {
        this.performanceMetrics.averageFps = 
          (this.performanceMetrics.averageFps * 0.9) + (fps * 0.1);
      }
    }

    this.performanceMetrics.lastFrameTime = currentTime;
  }

  // 설정 업데이트 메서드들
  updateConfig(newConfig) {
    this.config = { ...this.config, ...newConfig };
    this.initializeContext();
    this.logger.debug('렌더러 설정 업데이트됨', { config: this.config });
  }

  setMode(mode) {
    this.config.mode = mode;
    this.logger.info('렌더링 모드 변경됨', { mode });
  }

  // 외부 접근을 위한 유틸리티 메서드들
  getPerformanceMetrics() {
    return { ...this.performanceMetrics };
  }

  getConfig() {
    return { ...this.config };
  }

  // 리사이즈 처리
  resize(width, height) {
    this.canvas.width = width;
    this.canvas.height = height;
    this.initializeContext();
    this.logger.debug('캔버스 크기 조정됨', { width, height });
  }

  // 프레임을 이미지로 내보내기
  exportFrame(format = 'png') {
    try {
      return this.canvas.toDataURL(`image/${format}`);
    } catch (error) {
      this.logger.error('프레임 내보내기 실패', { error: error.message });
      return null;
    }
  }
}

// 정적 유틸리티 메서드들
export const PoseRendererUtils = {
  // 기본 설정 생성
  createDefaultConfig: () => ({
    mode: 'skeleton',
    showKeypoints: true,
    showSkeleton: true,
    showBoundingBox: false,
    showConfidence: true,
    showZones: true,
    showDebugInfo: false,
    skeletonColor: '#00ff00',
    keypointColor: '#ff0000',
    boundingBoxColor: '#0000ff',
    confidenceColor: '#ffffff',
    zoneColor: '#ffff00',
    keypointRadius: 4,
    skeletonWidth: 2,
    boundingBoxWidth: 2,
    fontSize: 12,
    confidenceThreshold: 0.3,
    keypointConfidenceThreshold: 0.1,
    enableSmoothing: true,
    maxFps: 30
  }),

  // 포즈 데이터 형식 검증
  validatePoseData: (poseData) => {
    const errors = [];

    if (!poseData || typeof poseData !== 'object') {
      errors.push('포즈 데이터는 객체여야 합니다');
      return { valid: false, errors };
    }

    if (!Array.isArray(poseData.persons)) {
      errors.push('포즈 데이터에 persons 배열이 포함되어야 합니다');
    }

    return {
      valid: errors.length === 0,
      errors
    };
  }
};
