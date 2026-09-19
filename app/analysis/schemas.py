from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Size2D(BaseModel):
    width: int
    height: int


class ModelPrediction(BaseModel):
    action_id: int
    action: str
    confidence: float
    probabilities: Dict[str, float]


class MotionFeatures(BaseModel):
    avg_center_speed: float
    max_center_speed: float
    avg_box_area: float
    area_change_ratio: float


class VLMDecisionResponse(BaseModel):
    action: Optional[str]
    confidence: float
    reason: str
    visible_ball: Optional[bool]
    needs_review: bool
    raw_response: str
    available: bool


class FinalDecisionResponse(BaseModel):
    action_id: int
    action: str
    confidence: float
    source: str
    needs_review: bool
    reason: str


class AnalysisRecordResponse(BaseModel):
    player: int
    clip_index: int
    start_frame: int
    end_frame: int
    segment_id: Optional[int] = None
    local_player_id: Optional[str] = None
    global_player_id: Optional[str] = None
    identity_confidence: Optional[float] = None
    r2plus1d: ModelPrediction
    motion: MotionFeatures
    vlm: Optional[VLMDecisionResponse]
    final: FinalDecisionResponse


class AnalysisSummaryResponse(BaseModel):
    clip_count: int
    action_counts: Dict[str, int]
    needs_review_count: int
    source_counts: Dict[str, int]


class VLMVideoAuditResponse(BaseModel):
    available: bool
    player_count_min: Optional[int] = None
    player_count_max: Optional[int] = None
    visible_player_descriptions: List[str] = Field(default_factory=list)
    actions: List[str] = Field(default_factory=list)
    main_state: str = ""
    confidence: float = 0.0
    limitations: str = ""
    raw_response: str = ""


class EventCandidateOwnerDetailResponse(BaseModel):
    """Candidate event evidence attributed to one rank-1 owner track."""

    event_type: str
    segment_id: Optional[int] = None
    start_frame: int
    end_frame: int
    confidence: float
    method: str
    status: str = "candidate"
    owner_global_player_id: str
    owner_local_player_ids: List[str] = Field(default_factory=list)
    owner_rank: int = 1
    owner_score: float = 0.0
    owner_clip_count: int = 0
    owner_action_match_count: int = 0
    owner_avg_confidence: float = 0.0
    owner_nearest_frame_gap: int = 0
    evidence: List[str] = Field(default_factory=list)


class LongVideoSegmentResponse(BaseModel):
    segment_id: int
    start_sec: float
    end_sec: float
    start_frame: int
    end_frame: int
    player_count: int
    summary: AnalysisSummaryResponse
    vlm_audit: Optional[VLMVideoAuditResponse] = None
    audit_status: str
    audit_notes: List[str] = Field(default_factory=list)


class PlayerBoxScoreEstimateResponse(BaseModel):
    points: int = 0
    shot_attempts: int = 0
    point_candidate_count: int = 0
    assists: int = 0
    rebounds: int = 0
    blocks: int = 0
    steals: int = 0
    confidence: float = 0.0
    method: str = "action_proxy_v1"
    status: str = "estimate_requires_confirmation"
    estimated_fields: List[str] = Field(default_factory=list)
    candidate_fields: List[str] = Field(default_factory=list)
    event_candidate_counts: Dict[str, int] = Field(default_factory=dict)
    event_candidate_details: List[EventCandidateOwnerDetailResponse] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


OfficialEventStatus = Literal[
    "candidate",
    "vision_confirmed",
    "edge_vlm_confirmed",
    "codex_confirmed",
    "human_confirmed",
    "needs_review",
    "rejected",
]


class EventEvidenceResponse(BaseModel):
    evidence_id: str
    kind: str
    source_video_id: str
    start_frame: int
    end_frame: int
    confidence: float = 0.0
    artifact_ref: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)


class GameEventResponse(BaseModel):
    """One immutable revision of an auditable basketball event."""

    event_id: str
    revision: int = Field(ge=1)
    event_type: Literal[
        "field_goal_attempt",
        "free_throw_attempt",
        "rebound",
        "assist",
        "block",
        "steal",
        "turnover",
        "foul",
    ]
    source_video_id: str
    start_frame: int
    end_frame: int
    release_frame: Optional[int] = None
    outcome_frame: Optional[int] = None
    team_id: Optional[str] = None
    primary_player_id: Optional[str] = None
    secondary_player_id: Optional[str] = None
    shot_value: Optional[Literal[1, 2, 3]] = None
    outcome: Optional[Literal["made", "missed", "unknown"]] = None
    rebound_type: Optional[Literal["offensive", "defensive", "team", "unknown"]] = None
    status: OfficialEventStatus = "candidate"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence: List[EventEvidenceResponse] = Field(default_factory=list)
    related_event_ids: List[str] = Field(default_factory=list)
    supersedes_revision: Optional[int] = None
    reviewer: Optional[str] = None
    reason: str = ""


class ReviewDecisionResponse(BaseModel):
    decision_id: str
    event_id: str
    expected_revision: int = Field(ge=1)
    decision: Literal["add", "confirm", "revise", "reject", "needs_review"]
    reviewer_type: Literal["edge_vlm", "codex", "human"]
    reviewer: str
    input_sha256: str
    labels: Dict[str, Any] = Field(default_factory=dict)
    evidence_refs: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""


class OfficialPlayerBoxScoreResponse(BaseModel):
    player_id: str
    team_id: str
    points: int = 0
    two_pt_made: int = 0
    two_pt_attempted: int = 0
    three_pt_made: int = 0
    three_pt_attempted: int = 0
    free_throw_made: int = 0
    free_throw_attempted: int = 0
    field_goals_made: int = 0
    field_goals_attempted: int = 0
    offensive_rebounds: int = 0
    defensive_rebounds: int = 0
    rebounds: int = 0
    assists: int = 0
    blocks: int = 0
    blocked_shots: int = 0
    steals: int = 0
    turnovers: int = 0
    fouls: int = 0
    event_ids: List[str] = Field(default_factory=list)
    unresolved_event_count: int = 0


class BoxScoreReconciliationIssueResponse(BaseModel):
    code: str
    severity: Literal["info", "warning", "error"]
    message: str
    event_ids: List[str] = Field(default_factory=list)


class BoxScoreReconciliationReportResponse(BaseModel):
    valid: bool
    accepted_event_count: int
    unresolved_event_count: int
    team_event_points: Dict[str, int] = Field(default_factory=dict)
    expected_team_points: Dict[str, int] = Field(default_factory=dict)
    unexplained_points: Dict[str, int] = Field(default_factory=dict)
    issues: List[BoxScoreReconciliationIssueResponse] = Field(default_factory=list)


class OfficialBoxScoreResponse(BaseModel):
    ruleset: str = "conservative-amateur-v1"
    status: Literal["official", "provisional", "needs_review"] = "provisional"
    players: List[OfficialPlayerBoxScoreResponse] = Field(default_factory=list)
    accepted_event_ids: List[str] = Field(default_factory=list)
    reconciliation: BoxScoreReconciliationReportResponse


class RawVideoAssetResponse(BaseModel):
    video_id: str
    filename: str
    sha256: str
    size_bytes: int


class OfficialIdentityTrackletResponse(BaseModel):
    tracklet_id: str
    source_video_id: str
    source_player_id: str
    team_id: str
    start_frame: int
    end_frame: int
    observation_count: int
    crop_count: int
    embedding: List[float] = Field(default_factory=list)
    embedding_model: str
    appearance_signature: Dict[str, float] = Field(default_factory=dict)
    sampled_boxes: List[Dict[str, float]] = Field(default_factory=list)
    face_embedding: List[float] = Field(default_factory=list)
    face_embedding_model: Optional[str] = None
    face_sample_count: int = 0
    face_embedding_quality: float = Field(default=0.0, ge=0.0, le=1.0)
    gallery_person_id: Optional[str] = None
    gallery_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class OfficialCanonicalIdentityResponse(BaseModel):
    player_id: str
    team_id: str
    tracklet_ids: List[str] = Field(default_factory=list)
    source_player_ids: List[str] = Field(default_factory=list)
    jersey_number: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: List[str] = Field(default_factory=list)


class OfficialIdentityGraphArtifactResponse(BaseModel):
    schema_version: str = "agu.official-identity.v1"
    raw_videos: List[RawVideoAssetResponse]
    config_sha256: str
    model_provenance: Dict[str, str] = Field(default_factory=dict)
    tracklets: List[OfficialIdentityTrackletResponse] = Field(default_factory=list)
    identities: List[OfficialCanonicalIdentityResponse] = Field(default_factory=list)
    tracklet_to_player_id: Dict[str, str] = Field(default_factory=dict)
    source_player_to_player_ids: Dict[str, List[str]] = Field(default_factory=dict)
    artifact_sha256: str = ""


class RawOnlyPredictionBundleResponse(BaseModel):
    schema_version: str = "agu.raw-only.v1"
    game_id: str
    raw_videos: List[RawVideoAssetResponse]
    config_sha256: str
    model_provenance: Dict[str, str] = Field(default_factory=dict)
    events: List[GameEventResponse] = Field(default_factory=list)
    inference_completed_at: str
    events_sha256: str
    bundle_sha256: str


class Point2DResponse(BaseModel):
    x: float
    y: float


class BoundingBoxResponse(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class PerceptionDetectionResponse(BaseModel):
    detection_id: str
    frame: int
    object_type: Literal["player", "basketball", "rim", "backboard", "referee"]
    bbox: BoundingBoxResponse
    confidence: float = Field(ge=0.0, le=1.0)
    track_id: Optional[str] = None
    player_id: Optional[str] = None
    team_id: Optional[str] = None
    keypoints: Dict[str, Point2DResponse] = Field(default_factory=dict)
    backend: str


class BallTrackPointResponse(BaseModel):
    frame: int
    center: Point2DResponse
    confidence: float = Field(ge=0.0, le=1.0)
    visible: bool = True
    predicted: bool = False


class BallTrackResponse(BaseModel):
    track_id: str
    points: List[BallTrackPointResponse] = Field(default_factory=list)
    backend: str = "agu_ball_track_v1"


class CourtCalibrationResponse(BaseModel):
    calibration_id: str
    source_video_id: str
    start_frame: int
    end_frame: int
    image_points: List[Point2DResponse]
    court_points: List[Point2DResponse]
    homography: List[List[float]]
    rim_center: Optional[Point2DResponse] = None
    reprojection_error_px: float
    status: Literal["valid", "needs_review", "invalid"]
    method: str


class PossessionTransitionResponse(BaseModel):
    frame: int
    from_state: str
    to_state: str
    team_id: Optional[str] = None
    player_id: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: List[str] = Field(default_factory=list)


class LongVideoPlayerSummaryResponse(BaseModel):
    player_id: str
    global_player_id: Optional[str] = None
    registered_display_name: Optional[str] = None
    identity_confidence: float = 0.0
    identity_method: str = "segment_local"
    identity_evidence: List[str] = Field(default_factory=list)
    segments_seen: int
    clip_count: int
    action_counts: Dict[str, int]
    needs_review_count: int
    average_confidence: float
    statistics: PlayerBoxScoreEstimateResponse = Field(default_factory=PlayerBoxScoreEstimateResponse)


class MergedLongVideoPlayerSummaryResponse(LongVideoPlayerSummaryResponse):
    merged_from_global_player_ids: List[str] = Field(default_factory=list)
    merge_confidence: float = 1.0
    merge_evidence: List[str] = Field(default_factory=list)


class JerseyNumberCandidateResponse(BaseModel):
    number: Optional[str] = None
    confidence: float = 0.0
    visible: bool = False
    source: str = "vlm_jersey_number_v1"
    reason: str = ""
    raw_response: str = ""


class PlayerIdentityFeatureResponse(BaseModel):
    player: int
    segment_id: Optional[int] = None
    local_player_id: Optional[str] = None
    start_frame: int
    end_frame: int
    first_center: List[float] = Field(default_factory=list)
    last_center: List[float] = Field(default_factory=list)
    appearance_signature: Dict[str, float] = Field(default_factory=dict)
    appearance_embedding: List[float] = Field(default_factory=list)
    embedding_model: str = "sidecar_hsv_hist_embedding_v1"
    embedding_dim: int = 0
    face_embedding: List[float] = Field(default_factory=list)
    face_prototype_embeddings: List[List[float]] = Field(default_factory=list)
    face_embedding_model: Optional[str] = None
    face_sample_count: int = 0
    face_embedding_quality: float = 0.0
    track_coverage: float = 0.0
    method: str = "sidecar_hsv_hist_embedding_v1"
    sampled_boxes: List[Dict[str, float]] = Field(default_factory=list)
    jersey_number_candidates: List[JerseyNumberCandidateResponse] = Field(default_factory=list)
    gallery_person_id: Optional[str] = None
    gallery_display_name: Optional[str] = None
    gallery_team_id: Optional[str] = None
    gallery_jersey_number: Optional[str] = None
    gallery_confidence: float = 0.0
    gallery_runner_up_confidence: float = -1.0
    gallery_sha256: Optional[str] = None
    gallery_match_status: str = "not_evaluated"
    gallery_match_reason: str = ""


class EventCandidateResponse(BaseModel):
    event_type: str
    player_id: Optional[str] = None
    segment_id: Optional[int] = None
    start_frame: int
    end_frame: int
    confidence: float
    method: str
    status: str = "candidate"
    evidence: List[str] = Field(default_factory=list)
    owner_candidates: List["EventOwnerCandidateResponse"] = Field(default_factory=list)


class EventOwnerCandidateResponse(BaseModel):
    global_player_id: str
    local_player_ids: List[str] = Field(default_factory=list)
    rank: int
    score: float
    clip_count: int
    action_match_count: int
    avg_confidence: float
    nearest_frame_gap: int
    evidence: List[str] = Field(default_factory=list)


class IdentityDuplicateCandidateResponse(BaseModel):
    left_global_player_id: str
    right_global_player_id: str
    confidence: float
    status: str = "candidate_requires_vlm_or_human_confirmation"
    method: str = "identity_duplicate_candidate_v1"
    recommended_action: str = "review_merge"
    left_local_player_ids: List[str] = Field(default_factory=list)
    right_local_player_ids: List[str] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)
    conflict_evidence: List[str] = Field(default_factory=list)


class ConfirmedIdentityMergeResponse(BaseModel):
    canonical_global_player_id: str
    merged_global_player_ids: List[str] = Field(default_factory=list)
    source: str = "manual_review"
    confidence: float = 1.0
    evidence: List[str] = Field(default_factory=list)


class VLMIdentityMergeDecisionResponse(BaseModel):
    left_global_player_id: str
    right_global_player_id: str
    is_same_player: bool = False
    confidence: float = 0.0
    canonical_global_player_id: Optional[str] = None
    merged_global_player_ids: List[str] = Field(default_factory=list)
    reason: str = ""
    evidence: List[str] = Field(default_factory=list)
    raw_response: str = ""
    available: bool = False
    source: str = "vlm_identity_merge_v1"


class LongVideoAuditSummaryResponse(BaseModel):
    total_segments: int
    passed: int
    warnings: int
    failed: int
    status_counts: Dict[str, int]


class IdentityGraphSummaryResponse(BaseModel):
    node_count: int = 0
    duplicate_candidate_count: int = 0
    confirmed_merge_count: int = 0
    vlm_decision_count: int = 0
    face_gallery_enabled: bool = False
    face_gallery_sha256: Optional[str] = None
    face_gallery_model_id: Optional[str] = None
    direct_face_gallery_match_count: int = 0
    face_gallery_anchor_propagation_count: int = 0
    face_gallery_rejected_match_count: int = 0
    method: str = "identity_graph_review_v1"
    notes: List[str] = Field(default_factory=list)


class ScoreboardCheckpointResponse(BaseModel):
    time_sec: float
    frame: int
    visible: bool = False
    left_score: Optional[int] = None
    right_score: Optional[int] = None
    period: Optional[str] = None
    game_clock: str = ""
    confidence: float = 0.0
    source: str = "vlm_scoreboard_burst_audit_v3"
    notes: List[str] = Field(default_factory=list)
    raw_response: str = ""


class ScoreboardSummaryResponse(BaseModel):
    enabled: bool = False
    status: str = "disabled"
    method: str = "vlm_scoreboard_burst_audit_v3"
    final_left_score: Optional[int] = None
    final_right_score: Optional[int] = None
    final_total_points: Optional[int] = None
    final_time_sec: Optional[float] = None
    checkpoints: List[ScoreboardCheckpointResponse] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class LongVideoAnalysisResponse(BaseModel):
    mode: str = "long_video_segmented"
    duration_sec: float
    fps: float
    frame_count: int
    segment_duration_sec: float
    segment_overlap_sec: float
    segments: List[LongVideoSegmentResponse]
    players: List[LongVideoPlayerSummaryResponse]
    event_candidates: List[EventCandidateResponse] = Field(default_factory=list)
    identity_duplicate_candidates: List[IdentityDuplicateCandidateResponse] = Field(default_factory=list)
    identity_merge_decisions: List[VLMIdentityMergeDecisionResponse] = Field(default_factory=list)
    confirmed_identity_merges: List[ConfirmedIdentityMergeResponse] = Field(default_factory=list)
    merged_players: List[MergedLongVideoPlayerSummaryResponse] = Field(default_factory=list)
    identity_graph_summary: IdentityGraphSummaryResponse = Field(default_factory=IdentityGraphSummaryResponse)
    scoreboard_summary: ScoreboardSummaryResponse = Field(default_factory=ScoreboardSummaryResponse)
    audit_summary: LongVideoAuditSummaryResponse
    box_score: Optional[OfficialBoxScoreResponse] = None


class AnalysisRequest(BaseModel):
    """Payload for running a new analysis pipeline."""

    # Reject misspelled or stale client fields at the API boundary.  In
    # particular, silently ignoring ``vlm_enabled`` would leave the default
    # ``low-confidence`` mode active instead of honoring the caller's intent.
    model_config = ConfigDict(extra="forbid")

    video_path: str = Field(..., description="Path to the video file to analyze.")
    vlm_mode: Literal["off", "low-confidence", "always"] = Field(
        default="low-confidence", description="VLM verification mode: off | low-confidence | always"
    )
    enable_box_score: bool = Field(
        default=False,
        description="If True, generate verified technical statistics and box score using native CV and local VLM.",
    )
    box_score_ruleset: str = Field(
        default="conservative-amateur-v1",
        description="Ruleset for box score reconciliation and assist/rebound criteria.",
    )
    box_score_min_confidence: float = Field(
        default=0.80,
        description="Minimum confidence for box score event confirmation.",
    )
    boxes_file: Optional[str] = Field(
        default=None, description="Path to an optional JSON file containing initial bounding boxes."
    )
    max_frames: Optional[int] = Field(default=None, description="Optional maximum number of frames to process.")
    generate_video: bool = Field(default=True, description="If True, generates and saves an annotated output video.")
    tracker_conf_thres: float = Field(
        default=0.3, description="YOLO detection confidence threshold (lower = more players)."
    )
    tracker_iou_thres: float = Field(default=0.6, description="YOLO NMS IOU threshold.")
    tracker_min_appear_ratio: float = Field(
        default=0.02, description="Min ratio of frames a player must appear in (lower = more players)."
    )
    tracker_min_appear_abs: int = Field(default=5, description="Min absolute frame count to keep a player track.")
    vid_stride: Optional[int] = Field(default=None, description="Override default vid_stride (lower = more clips).")
    action_vid_stride: Optional[int] = Field(
        default=None, description="Override accelerated action clip stride for segmented analysis."
    )
    tracking_fps: Optional[float] = Field(
        default=None, description="Optional YOLO tracking frame-rate cap. Lower values speed tracking."
    )
    yolo_imgsz: Optional[int] = Field(
        default=None, description="Optional YOLO inference image size. Lower values speed tracking."
    )
    max_players_per_segment: Optional[int] = Field(
        default=None, description="Optional cap for active YOLO player tracks per segment."
    )
    yolo_device: Optional[str] = Field(
        default=None, description="Optional YOLO device override, for example cpu, cuda, or mps."
    )
    tracker_backend: Optional[str] = Field(
        default=None, description="Optional tracker backend override: bytetrack, botsort, or custom."
    )
    yolo_tracker_config: Optional[str] = Field(
        default=None, description="Optional Ultralytics tracker YAML, for example bytetrack.yaml or botsort.yaml."
    )
    yolo_reid_enabled: Optional[bool] = Field(
        default=None, description="If True, generate a BoT-SORT tracker config with ReID enabled."
    )
    yolo_reid_model: Optional[str] = Field(
        default=None, description="ReID model for BoT-SORT, for example auto or a classifier model path."
    )
    identity_embedding_backend: Optional[str] = Field(
        default=None,
        description="Optional identity embedding backend: torchvision_mobilenet_v3_small or sidecar_hsv_hist.",
    )
    identity_embedding_weights: Optional[str] = Field(
        default=None,
        description="Optional identity embedding weights: default, imagenet1k_v1, none, or an AGU ReID checkpoint path.",
    )
    identity_embedding_device: Optional[str] = Field(
        default=None, description="Optional identity embedding device: auto, cpu, cuda, mps, or mps_if_available."
    )
    jersey_number_vlm_enabled: Optional[bool] = Field(
        default=None, description="If True, ask the configured VLM to read jersey numbers from sampled player crops."
    )
    jersey_number_vlm_frames: Optional[int] = Field(
        default=None, description="Number of sampled player crops to send for jersey number VLM recognition."
    )
    confirmed_identity_merges: List[ConfirmedIdentityMergeResponse] = Field(
        default_factory=list,
        description="Optional confirmed global-player merges used to produce merged long-video player statistics.",
    )
    vlm_identity_merge_enabled: Optional[bool] = Field(
        default=None,
        description="If True, use VLM to review duplicate global-player candidates and emit confirmed merges.",
    )
    vlm_identity_merge_max_candidates: Optional[int] = Field(
        default=None, description="Maximum duplicate identity candidates sent to VLM for merge review."
    )
    vlm_identity_merge_confidence: Optional[float] = Field(
        default=None, description="Minimum VLM confidence required to convert a merge decision into a confirmed merge."
    )
    r2plus1d_device: Optional[str] = Field(
        default=None, description="Optional R(2+1)D device override: auto, cpu, cuda, mps, or mps_if_available."
    )
    low_confidence: Optional[float] = Field(default=None, description="Override default low_confidence threshold.")
    high_confidence: Optional[float] = Field(default=None, description="Override default high_confidence threshold.")
    max_runtime_sec: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Optional cooperative analysis deadline in seconds; 0 disables the deadline.",
    )
    segmented_analysis: bool = Field(
        default=True, description="If True, analyze videos through unified overlapped segments."
    )
    long_video_mode: bool = Field(
        default=False, description="If True, run segmented long-video analysis with VLM audit."
    )
    segment_duration_sec: float = Field(default=15.0, description="Long-video segment duration in seconds.")
    segment_overlap_sec: float = Field(default=2.0, description="Overlap between long-video segments in seconds.")
    segment_start_sec: float = Field(default=0.0, description="Start offset for long-video segmented analysis.")
    segment_end_sec: Optional[float] = Field(
        default=None, description="Optional end offset for long-video segmented analysis."
    )
    max_segments: Optional[int] = Field(
        default=None, description="Optional cap on long-video segments for smoke tests."
    )
    vlm_audit: bool = Field(
        default=True, description="If True, run VLM contact-sheet audit for each long-video segment."
    )
    vlm_audit_frames: int = Field(
        default=6, description="Number of frames to sample into each VLM audit contact sheet."
    )
    scoreboard_audit: bool = Field(
        default=False, description="If True, ask VLM to read visible scoreboard samples for score consistency checks."
    )
    scoreboard_audit_interval_sec: float = Field(
        default=120.0, description="Approximate interval between scoreboard review samples."
    )
    scoreboard_audit_max_frames: int = Field(
        default=4, description="Maximum sampled frames sent to the scoreboard VLM audit."
    )


class AnalysisResponse(BaseModel):
    """Full payload returned from a successful analysis."""

    schema_version: str = "1.0"
    pipeline_manifest: Dict[str, Any] = Field(default_factory=dict)
    video: str
    created_at_unix: float
    runtime_seconds: float
    frame_size: Size2D
    seq_length: int
    vid_stride: int
    tracker_backend: Optional[str] = None
    tracker_config: Optional[str] = None
    reid_enabled: bool = False
    identity_embedding_backend: Optional[str] = None
    identity_embedding_model: Optional[str] = None
    vlm_mode: str
    ollama_model: Optional[str]
    records: list[AnalysisRecordResponse]
    summary: AnalysisSummaryResponse
    player_identity_features: List[PlayerIdentityFeatureResponse] = Field(default_factory=list)
    long_video: Optional[LongVideoAnalysisResponse] = None
    box_score: Optional[OfficialBoxScoreResponse] = None


class AnalysisRunAsyncResponse(BaseModel):
    task_id: str
    status: str
    message: str


class AnalysisTaskStatusResponse(BaseModel):
    task_id: str
    request_id: Optional[str] = None
    status: str
    progress: int
    error: Optional[str] = None
    result: Optional[AnalysisResponse] = None
    created_at_unix: Optional[float] = None
    updated_at_unix: Optional[float] = None
