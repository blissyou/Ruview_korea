//! 교차 공간(Cross-room) 신원 지속성 유지 모듈.
//!
//! 카메라 없이도 각 방의 전자기적 프로필을 핑거프린팅(fingerprinting)하고, 
//! 출입 이벤트를 추적하며, 전이 경계에서 인원 임베딩을 매칭함으로써 
//! 여러 방에 걸친 신원 지속성을 유지합니다.
//!
//! # 알고리즘
//! 1. 각 방은 정적 CSI 프로필의 128차원 AETHER 임베딩으로 핑거프린팅됨
//! 2. 방 경계 근처에서 트랙(track)을 상실하면, 해당 인원의 현재 임베딩과 함께 퇴장(exit) 이벤트 기록
//! 3. 60초 이내에 인접한 방에서 새로운 트랙이 나타나면, 최근 퇴장 기록들과 임베딩 비교
//! 4. 코사인 유사도가 0.80보다 크면, 두 신원을 동일 인물로 연결
//!
//! # 불변 조건 (Invariants)
//! - 교차 공간 매칭은 코사인 유사도 > 0.80 및 시간 차이 < 60초를 모두 만족해야 함
//! - 전이 그래프(Transition graph)는 추가만 가능한 구조 (변경 불가능한 감사 추적 제공)
//! - 이미지 데이터는 저장되지 않음 — 128차원 임베딩과 구조적 이벤트만 유지
//! - 배포당 최대 100개의 방 지원
//!
//! # 참고 문헌
//! - ADR-030 티어 5: 교차 공간 신원 지속성

// ---------------------------------------------------------------------------
// 에러 타입
// ---------------------------------------------------------------------------

/// 교차 공간 연산 중 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum CrossRoomError {
    /// 방 용량 초과.
    #[error("최대 방 개수 초과: 제한 수치는 {max}개입니다")]
    MaxRoomsExceeded { max: usize },

    /// 방을 찾을 수 없음.
    #[error("알 수 없는 방 ID: {0}")]
    UnknownRoom(u64),

    /// 임베딩 차원 불일치.
    #[error("임베딩 차원 불일치: 예상치는 {expected}이나, {got} 보유")]
    EmbeddingDimensionMismatch { expected: usize, got: usize },

    /// 매칭을 위한 시간 간격 유효하지 않음.
    #[error("시간 간격 {gap_s:.1}초가 최대 허용치인 {max_s:.1}초를 초과했습니다")]
    TemporalGapExceeded { gap_s: f64, max_s: f64 },
}

// ---------------------------------------------------------------------------
// 설정
// ---------------------------------------------------------------------------

/// 교차 공간 신원 추적 설정을 위한 구조체.
#[derive(Debug, Clone)]
pub struct CrossRoomConfig {
    /// 임베딩 차원 (일반적으로 128).
    pub embedding_dim: usize,
    /// 교차 공간 매칭을 위한 최소 코사인 유사도.
    pub min_similarity: f32,
    /// 교차 공간 매칭을 위한 최대 시간 간격 (초).
    pub max_gap_s: f64,
    /// 배포 환경의 최대 방 개수.
    pub max_rooms: usize,
    /// 유지할 최대 미매칭 퇴장 이벤트 수.
    pub max_pending_exits: usize,
}

impl Default for CrossRoomConfig {
    fn default() -> Self {
        Self {
            embedding_dim: 128,
            min_similarity: 0.80,
            max_gap_s: 60.0,
            max_rooms: 100,
            max_pending_exits: 200,
        }
    }
}

// ---------------------------------------------------------------------------
// 도메인 타입
// ---------------------------------------------------------------------------

/// 방의 전자기적 핑거프린트.
#[derive(Debug, Clone)]
pub struct RoomFingerprint {
    /// 방 식별자.
    pub room_id: u64,
    /// 핑거프린트 임베딩 벡터.
    pub embedding: Vec<f32>,
    /// 마지막으로 핑거프린트가 계산된 타임스탬프 (마이크로초).
    pub computed_at_us: u64,
    /// 이 핑거프린트에 기여한 노드 수.
    pub node_count: usize,
}

/// 퇴장 이벤트: 사람이 방을 나가는 상황.
#[derive(Debug, Clone)]
pub struct ExitEvent {
    /// 퇴장 시점의 인원 임베딩.
    pub embedding: Vec<f32>,
    /// 퇴장한 방 ID.
    pub room_id: u64,
    /// 해당 방에서의 인원 트랙 ID.
    pub track_id: u64,
    /// 퇴장 타임스탬프 (마이크로초).
    pub timestamp_us: u64,
    /// 이 퇴장 기록이 입장 기록과 매칭되었는지 여부.
    pub matched: bool,
}

/// 입장 이벤트: 사람이 방에 나타나는 상황.
#[derive(Debug, Clone)]
pub struct EntryEvent {
    /// 입장 시점의 인원 임베딩.
    pub embedding: Vec<f32>,
    /// 입장한 방 ID.
    pub room_id: u64,
    /// 해당 방에서의 인원 트랙 ID.
    pub track_id: u64,
    /// 입장 타임스탬프 (마이크로초).
    pub timestamp_us: u64,
}

/// 교차 공간 전이 기록 (변경 불가능).
#[derive(Debug, Clone)]
pub struct TransitionEvent {
    /// 전이한 인원 ID.
    pub person_id: u64,
    /// 출발한 방 ID.
    pub from_room: u64,
    /// 도착한 방 ID.
    pub to_room: u64,
    /// 퇴장 시의 트랙 ID.
    pub exit_track_id: u64,
    /// 입장 시의 트랙 ID.
    pub entry_track_id: u64,
    /// 퇴장 및 입장 임베딩 간의 코사인 유사도.
    pub similarity: f32,
    /// 퇴장과 입장 사이의 시간 간격 (초).
    pub gap_s: f64,
    /// 전이 발생 타임스탬프 (입장 시점).
    pub timestamp_us: u64,
}

/// 미매칭 퇴장 기록들과 입장 이벤트를 매칭한 시도 결과.
#[derive(Debug, Clone)]
pub struct MatchResult {
    /// 매칭 성공 여부.
    pub matched: bool,
    /// 매칭된 경우의 전이 이벤트 정보.
    pub transition: Option<TransitionEvent>,
    /// 확인한 후보군 수.
    pub candidates_checked: usize,
    /// 발견된 최적 유사도 (임계값 미만이라도 표시).
    pub best_similarity: f32,
}

// ---------------------------------------------------------------------------
// 교차 공간 신원 트래커
// ---------------------------------------------------------------------------

/// 교차 공간 신원 지속성 트래커.
///
/// 방별 핑거프린트, 대기 중인 퇴장 이벤트, 그리고 변경 불가능한 전이 그래프를 
/// 유지합니다. 시간적 제약 조건 하에서 코사인 유사도를 이용해 
/// 방 사이의 인원 임베딩을 매칭합니다.
#[derive(Debug)]
pub struct CrossRoomTracker {
    config: CrossRoomConfig,
    /// room_id를 인덱스로 하는 방 핑거프린트 목록.
    rooms: Vec<RoomFingerprint>,
    /// 대기 중인 (아직 매칭되지 않은) 퇴장 이벤트들.
    pending_exits: Vec<ExitEvent>,
    /// 추가만 가능한 변경 불가능한 전이 로그.
    transitions: Vec<TransitionEvent>,
    /// 교차 공간 신원 할당을 위한 다음 인원 ID.
    next_person_id: u64,
}

impl CrossRoomTracker {
    /// 새로운 교차 공간 트래커를 생성합니다.
    pub fn new(config: CrossRoomConfig) -> Self {
        Self {
            config,
            rooms: Vec::new(),
            pending_exits: Vec::new(),
            transitions: Vec::new(),
            next_person_id: 1,
        }
    }

    /// 방 핑거프린트를 등록합니다.
    pub fn register_room(&mut self, fingerprint: RoomFingerprint) -> Result<(), CrossRoomError> {
        if self.rooms.len() >= self.config.max_rooms {
            return Err(CrossRoomError::MaxRoomsExceeded {
                max: self.config.max_rooms,
            });
        }
        if fingerprint.embedding.len() != self.config.embedding_dim {
            return Err(CrossRoomError::EmbeddingDimensionMismatch {
                expected: self.config.embedding_dim,
                got: fingerprint.embedding.len(),
            });
        }
        // 이미 등록된 방이면 기존 핑거프린트 교체
        if let Some(existing) = self
            .rooms
            .iter_mut()
            .find(|r| r.room_id == fingerprint.room_id)
        {
            *existing = fingerprint;
        } else {
            self.rooms.push(fingerprint);
        }
        Ok(())
    }

    /// 인원의 방 퇴장을 기록합니다.
    pub fn record_exit(&mut self, event: ExitEvent) -> Result<(), CrossRoomError> {
        if event.embedding.len() != self.config.embedding_dim {
            return Err(CrossRoomError::EmbeddingDimensionMismatch {
                expected: self.config.embedding_dim,
                got: event.embedding.len(),
            });
        }
        // 용량이 가득 찬 경우 가장 오래된 기록 제거
        if self.pending_exits.len() >= self.config.max_pending_exits {
            self.pending_exits.remove(0);
        }
        self.pending_exits.push(event);
        Ok(())
    }

    /// 입장 이벤트를 대기 중인 퇴장 기록들과 매칭 시도합니다.
    ///
    /// 매칭이 발견되면 TransitionEvent를 생성하고 해당 퇴장 기록을 
    /// 매칭됨으로 표시합니다. 매칭 결과를 반환합니다.
    pub fn match_entry(&mut self, entry: &EntryEvent) -> Result<MatchResult, CrossRoomError> {
        if entry.embedding.len() != self.config.embedding_dim {
            return Err(CrossRoomError::EmbeddingDimensionMismatch {
                expected: self.config.embedding_dim,
                got: entry.embedding.len(),
            });
        }

        let mut best_idx: Option<usize> = None;
        let mut best_sim: f32 = -1.0;
        let mut candidates_checked = 0;

        for (idx, exit) in self.pending_exits.iter().enumerate() {
            if exit.matched || exit.room_id == entry.room_id {
                continue;
            }

            // 시간적 제약 확인
            let gap_us = entry.timestamp_us.saturating_sub(exit.timestamp_us);
            let gap_s = gap_us as f64 / 1_000_000.0;
            if gap_s > self.config.max_gap_s {
                continue;
            }

            candidates_checked += 1;

            let sim = cosine_similarity_f32(&exit.embedding, &entry.embedding);
            if sim > best_sim {
                best_sim = sim;
                if sim >= self.config.min_similarity {
                    best_idx = Some(idx);
                }
            }
        }

        if let Some(idx) = best_idx {
            let exit = &self.pending_exits[idx];
            let gap_us = entry.timestamp_us.saturating_sub(exit.timestamp_us);
            let gap_s = gap_us as f64 / 1_000_000.0;

            let person_id = self.next_person_id;
            self.next_person_id += 1;

            let transition = TransitionEvent {
                person_id,
                from_room: exit.room_id,
                to_room: entry.room_id,
                exit_track_id: exit.track_id,
                entry_track_id: entry.track_id,
                similarity: best_sim,
                gap_s,
                timestamp_us: entry.timestamp_us,
            };

            // 퇴장 기록을 매칭됨으로 표시
            self.pending_exits[idx].matched = true;

            // 변경 불가능한 전이 로그에 추가
            self.transitions.push(transition.clone());

            Ok(MatchResult {
                matched: true,
                transition: Some(transition),
                candidates_checked,
                best_similarity: best_sim,
            })
        } else {
            Ok(MatchResult {
                matched: false,
                transition: None,
                candidates_checked,
                best_similarity: if best_sim >= 0.0 { best_sim } else { 0.0 },
            })
        }
    }

    /// 최대 허용 시간 간격을 초과한 오래된 퇴장 기록들을 만료시킵니다.
    pub fn expire_exits(&mut self, current_us: u64) {
        let max_gap_us = (self.config.max_gap_s * 1_000_000.0) as u64;
        self.pending_exits.retain(|exit| {
            !exit.matched && current_us.saturating_sub(exit.timestamp_us) <= max_gap_us
        });
    }

    /// 등록된 방 개수를 반환합니다.
    pub fn room_count(&self) -> usize {
        self.rooms.len()
    }

    /// 대기 중인 (미매칭) 퇴장 이벤트 수를 반환합니다.
    pub fn pending_exit_count(&self) -> usize {
        self.pending_exits.iter().filter(|e| !e.matched).count()
    }

    /// 기록된 전이 이벤트 수를 반환합니다.
    pub fn transition_count(&self) -> usize {
        self.transitions.len()
    }

    /// 특정 인원에 대한 모든 전이 기록을 가져옵니다.
    pub fn transitions_for_person(&self, person_id: u64) -> Vec<&TransitionEvent> {
        self.transitions
            .iter()
            .filter(|t| t.person_id == person_id)
            .collect()
    }

    /// 두 방 사이의 모든 전이 기록을 가져옵니다.
    pub fn transitions_between(&self, from_room: u64, to_room: u64) -> Vec<&TransitionEvent> {
        self.transitions
            .iter()
            .filter(|t| t.from_room == from_room && t.to_room == to_room)
            .collect()
    }

    /// 방 ID에 해당하는 핑거프린트를 가져옵니다.
    pub fn room_fingerprint(&self, room_id: u64) -> Option<&RoomFingerprint> {
        self.rooms.iter().find(|r| r.room_id == room_id)
    }
}

/// 두 f32 벡터 간의 코사인 유사도를 계산합니다.
fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    let denom = norm_a * norm_b;
    if denom < 1e-9 {
        0.0
    } else {
        dot / denom
    }
}

// ---------------------------------------------------------------------------
// 테스트 코드
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
...
    #[test]
    fn test_successful_cross_room_match() {
        let mut tracker = CrossRoomTracker::new(small_config());

        // 1번 방에서 인원 퇴장
        let exit_emb = [0.9, 0.1, 0.0, 0.0];
        tracker
            .record_exit(make_exit(1, 100, exit_emb, 1_000_000))
            .unwrap();

        // 동일 인물이 2번 방으로 입장 (유사한 임베딩, 60초 이내)
        let entry_emb = [0.88, 0.12, 0.01, 0.0];
        let entry = make_entry(2, 200, entry_emb, 5_000_000);
        let result = tracker.match_entry(&entry).unwrap();

        assert!(result.matched);
        let t = result.transition.unwrap();
        assert_eq!(t.from_room, 1);
        assert_eq!(t.to_room, 2);
        assert!(t.similarity >= 0.80);
        assert!(t.gap_s < 60.0);
    }

    #[test]
    fn test_no_match_different_person() {
        let mut tracker = CrossRoomTracker::new(small_config());

        tracker
            .record_exit(make_exit(1, 100, [1.0, 0.0, 0.0, 0.0], 1_000_000))
            .unwrap();

        // 전혀 다른 임베딩
        let entry = make_entry(2, 200, [0.0, 0.0, 0.0, 1.0], 5_000_000);
        let result = tracker.match_entry(&entry).unwrap();

        assert!(!result.matched);
        assert!(result.transition.is_none());
    }

    #[test]
    fn test_no_match_temporal_gap_exceeded() {
        let mut tracker = CrossRoomTracker::new(small_config());

        tracker
            .record_exit(make_exit(1, 100, [1.0, 0.0, 0.0, 0.0], 0))
            .unwrap();

        // 동일 임베딩이지만 120초 후 입장
        let entry = make_entry(2, 200, [1.0, 0.0, 0.0, 0.0], 120_000_000);
        let result = tracker.match_entry(&entry).unwrap();

        assert!(!result.matched, "60초 이상의 간격은 매칭되지 않아야 함");
    }
...
    #[test]
    fn test_expire_exits() {
        let mut tracker = CrossRoomTracker::new(small_config());

        tracker
            .record_exit(make_exit(1, 100, [1.0, 0.0, 0.0, 0.0], 0))
            .unwrap();
        tracker
            .record_exit(make_exit(2, 200, [0.0, 1.0, 0.0, 0.0], 50_000_000))
            .unwrap();

        assert_eq!(tracker.pending_exit_count(), 2);

        // 70초 시점에서 만료 처리 — 첫 번째 퇴장(0초 시점) 기록이 만료되어야 함
        tracker.expire_exits(70_000_000);
        assert_eq!(tracker.pending_exit_count(), 1);
    }
...
    #[test]
    fn test_cosine_similarity_identical() {
        let a = vec![1.0_f32, 2.0, 3.0, 4.0];
        let sim = cosine_similarity_f32(&a, &a);
        assert!((sim - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = vec![1.0_f32, 0.0, 0.0, 0.0];
        let b = vec![0.0_f32, 1.0, 0.0, 0.0];
        let sim = cosine_similarity_f32(&a, &b);
        assert!(sim.abs() < 1e-5);
    }
}
